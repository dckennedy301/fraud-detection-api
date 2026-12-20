import numpy as np
from sklearn.metrics import average_precision_score

from fraud_detection.config import ALERT_RATE, TARGET
from fraud_detection.features import BASIC_FEATURES, FEATURES
from fraud_detection.model import FraudModel
from fraud_detection.train import at_budget, block_threshold, split


def test_split_is_by_time(transactions):
    tr, va, te = split(transactions)
    assert tr["step"].max() < va["step"].min() <= va["step"].max() < te["step"].min()


def test_served_model_matches_reported_metrics(model, transactions):
    """The saved booster must be the early-stopped one the metrics describe."""
    _, _, te = split(transactions)
    scores = model.score(te)
    assert np.isclose(average_precision_score(te[TARGET], scores), model.metadata.metrics["pr_auc"])
    assert model.booster.num_boosted_rounds() == model.metadata.metrics["best_iteration"] + 1


def test_explain_matches_score(model, transactions):
    rows = transactions.sample(300, random_state=1)
    scores, reasons = model.explain(rows)
    assert np.allclose(scores, model.score(rows), atol=1e-5)
    assert len(reasons) == len(rows)
    for r in (r for rs in reasons for r in rs):
        assert r["impact"] > 0 and r["display"]


def test_thresholds_follow_the_alert_budget(model, transactions):
    _, va, _ = split(transactions)
    alert_rate = (model.score(va) >= model.metadata.review_threshold).mean()
    assert abs(alert_rate - ALERT_RATE) < 0.002
    assert model.metadata.block_threshold >= model.metadata.review_threshold


def test_decisions(model):
    review, block = model.metadata.review_threshold, model.metadata.block_threshold
    assert model.decision(0.0) == "allow"
    assert model.decision(review) == "review" or block <= review
    assert model.decision(1.0) == "block" or block == 1.0
    assert list(model.decisions(np.array([0.0, 1.0]))) == [model.decision(0.0), model.decision(1.0)]


def test_block_threshold_needs_precision_and_volume():
    y = np.array([1] * 20 + [0] * 1000)
    scores = np.concatenate([np.full(20, 0.9), np.linspace(0, 0.5, 1000)])
    # At 0.50: 20 frauds and 1 normal transaction above the line (95% precision).
    assert block_threshold(y, scores, floor=0.1) == 0.5
    assert block_threshold(y, scores, floor=0.6) == 0.6  # never below the review line
    few = np.array([1] * 5 + [0] * 1000)  # too few frauds to trust a block line
    assert block_threshold(few, np.concatenate([np.full(5, 0.9), scores[20:]]), 0.1) == 1.0
    assert block_threshold(np.zeros(100), np.linspace(0, 1, 100), floor=0.0) == 1.0


def test_at_budget():
    y = np.array([1, 0, 1, 0])
    amount = np.array([100.0, 1.0, 50.0, 1.0])
    out = at_budget(y, amount, np.array([0.9, 0.8, 0.1, 0.0]), rate=0.25)
    assert out == {"recall": 0.5, "value_caught": 100 / 150, "precision": 1.0}


def test_model_beats_baselines(model):
    m = model.metadata.metrics
    assert m["pr_auc"] > m["largest_amount_pr_auc"]
    assert m["recall"] >= m["largest_amount_recall_at_budget"]


def test_leakage_audit(report):
    audit = report["leakage_audit"]
    assert audit["fraud_moving_whole_balance"] > 0.9
    assert audit["normal_moving_whole_balance"] == 0
    assert audit["with_sender_balance"]["pr_auc"] >= audit["without"]["pr_auc"]


def test_report_has_chart_data(report):
    assert set(report["pr"]) == {"xgboost", "largest_amount", "logistic_regression"}
    assert len(report["budget"]["rates"]) == len(report["budget"]["xgboost"]["recall"])
    assert report["training"]["best_round"] == report["summary"]["best_iteration"] + 1
    assert len(report["by_hour"]) == 24
    assert {i["feature"] for i in report["importance"]} == set(FEATURES)


def test_basic_model_uses_transaction_features_only(basic_dir):
    assert FraudModel.load(basic_dir).metadata.feature_names == BASIC_FEATURES
