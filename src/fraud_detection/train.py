"""Train, compare against baselines, set thresholds from the alert budget, audit for
leakage, save.

The split is by time, never random: train on earlier days, choose thresholds on the
next ones, report on the last ones, as the model would be used.

Usage:
    python -m fraud_detection.train                      # full model (run `make data` first)
    python -m fraud_detection.train --features basic     # transaction-only model
    python -m fraud_detection.train --challenger         # save to models/challenger
    python -m fraud_detection.train --synthetic          # fake data, for CI and smoke tests
"""

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.config import (
    ALERT_RATE,
    BLOCK_GRID_STEP,
    BLOCK_PRECISION,
    HOLDOUT_FILE,
    LEAKY_COLUMNS,
    MIN_BLOCK_CASES,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
    RANDOM_SEED,
    RECIPIENTS_FILE,
    TARGET,
    TEST_DAYS,
    TRAIN_DAYS,
    TRANSACTIONS_FILE,
    VALID_DAYS,
)
from fraud_detection.features import (
    BASIC_FEATURES,
    FEATURE_DESCRIPTIONS,
    FEATURES,
    TRANSACTION_COLUMNS,
    build_features,
)
from fraud_detection.model import FraudModel, ModelMetadata
from fraud_detection.monitoring import REFERENCE_FILE, build_reference
from fraud_detection.store import STORE_FILE, build_store

log = logging.getLogger(__name__)

FEATURE_SETS = {"full": FEATURES, "basic": BASIC_FEATURES}

XGB_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "tree_method": "hist",
    # Early stopping watches the last metric (precision-recall AUC) on validation data.
    "eval_metric": ["logloss", "aucpr"],
    "early_stopping_rounds": 50,
    "random_state": RANDOM_SEED,
}


def split(tx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return tuple(
        tx[tx["day"].isin(days)].reset_index(drop=True)
        for days in (TRAIN_DAYS, VALID_DAYS, TEST_DAYS)
    )


# ── Thresholds and metrics ───────────────────────────────────────────────────


def review_threshold(valid_scores: np.ndarray) -> float:
    """Alerts sized to the fraud team: the top ALERT_RATE of validation scores."""
    return float(np.quantile(valid_scores, 1 - ALERT_RATE))


def block_threshold(y: np.ndarray, scores: np.ndarray, floor: float) -> float:
    """Lowest round score level (BLOCK_GRID_STEP steps) at which validation alerts are
    at least BLOCK_PRECISION fraud, with at least MIN_BLOCK_CASES frauds above it.
    1.0 (never block) if there is none."""
    for level in np.arange(BLOCK_GRID_STEP, 1.0, BLOCK_GRID_STEP):
        level = round(float(level), 2)
        above = scores >= level
        if level < floor or y[above].sum() < MIN_BLOCK_CASES:
            continue
        if y[above].mean() >= BLOCK_PRECISION:
            return level
    return 1.0


def at_budget(y: np.ndarray, amount: np.ndarray, scores: np.ndarray, rate: float) -> dict:
    """Review the riskiest `rate` share: how much fraud (count and value) is caught."""
    k = max(1, int(round(rate * len(y))))
    top = np.argsort(-scores, kind="stable")[:k]
    fraud_value = amount[y == 1].sum()
    return {
        "recall": float(y[top].sum() / max(y.sum(), 1)),
        "value_caught": float(amount[top][y[top] == 1].sum() / fraud_value) if fraud_value else 0.0,
        "precision": float(y[top].mean()),
    }


def evaluate(y, amount, scores, review_t: float, block_t: float, n_days: int) -> dict:
    """Test-set results of the decision policy, in the fraud team's terms."""
    alerted = scores >= review_t
    blocked = scores >= block_t
    fraud = y == 1
    fraud_value = amount[fraud].sum()
    return {
        "pr_auc": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "alert_rate": alerted.mean(),
        "alerts_per_day": alerted.sum() / n_days,
        "recall": (alerted & fraud).sum() / fraud.sum(),
        "value_caught": amount[alerted & fraud].sum() / fraud_value,
        "precision": (alerted & fraud).sum() / max(alerted.sum(), 1),
        "false_alerts_per_1000": 1000 * (alerted & ~fraud).sum() / len(y),
        "block_rate": blocked.mean(),
        "block_precision": (blocked & fraud).sum() / blocked.sum() if blocked.any() else 0.0,
        "block_recall": (blocked & fraud).sum() / fraud.sum(),
        "fraud_rate": fraud.mean(),
        "fraud_per_day": fraud.sum() / n_days,
        "fraud_value_per_day": fraud_value / n_days,
        "value_caught_per_day": amount[alerted & fraud].sum() / n_days,
    }


# ── Models ───────────────────────────────────────────────────────────────────


def fit_xgb(x_tr, y_tr, x_va, y_va) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**XGB_PARAMS).fit(
        x_tr, y_tr, eval_set=[(x_tr, y_tr), (x_va, y_va)], verbose=False
    )


def leakage_audit(tr, va, te, x_tr, x_va, x_te, y_tr, y_va, y_te, honest: np.ndarray) -> dict:
    """What the model would score if it could see the sender's balance."""

    def with_sender(df: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
        return x.assign(**{c: np.log1p(df[c].clip(lower=0)).to_numpy() for c in LEAKY_COLUMNS})

    clf = fit_xgb(with_sender(tr, x_tr), y_tr, with_sender(va, x_va), y_va)
    leaky = clf.predict_proba(with_sender(te, x_te))[:, 1]
    fraud = te[te[TARGET] == 1]
    normal = te[te[TARGET] == 0]
    amount = te["amount"].to_numpy()

    def summary(scores):
        return {
            "roc_auc": round(float(roc_auc_score(y_te, scores)), 4),
            "pr_auc": round(float(average_precision_score(y_te, scores)), 4),
            "recall_at_budget": round(at_budget(y_te, amount, scores, ALERT_RATE)["recall"], 4),
        }

    drains = (fraud["amount"] == fraud["sender_balance_before"]).mean()
    return {
        "with_sender_balance": summary(leaky),
        "without": summary(honest),
        "fraud_moving_whole_balance": round(float(drains), 4),
        "normal_moving_whole_balance": round(
            float((normal["amount"] == normal["sender_balance_before"]).mean()), 4
        ),
    }


def train(tx: pd.DataFrame, source: str, feature_set: str = "full", audit: bool = True):
    """Returns (model, chart report, monitoring and serving artefacts)."""
    names = FEATURE_SETS[feature_set]
    tr, va, te = split(tx)
    x_tr, x_va, x_te = (build_features(d) for d in (tr, va, te))
    y_tr, y_va, y_te = (d[TARGET].to_numpy() for d in (tr, va, te))
    amount_te = te["amount"].to_numpy()

    clf = fit_xgb(x_tr[names], y_tr, x_va[names], y_va)
    valid_scores = clf.predict_proba(x_va[names])[:, 1]
    test_scores = clf.predict_proba(x_te[names])[:, 1]
    review_t = review_threshold(valid_scores)
    block_t = block_threshold(y_va, valid_scores, floor=review_t)

    # Baselines on the same test days: the biggest transactions first, and a
    # logistic regression on the same features.
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    logreg_scores = logreg.fit(x_tr[names], y_tr).predict_proba(x_te[names])[:, 1]
    baselines = {"largest_amount": amount_te, "logistic_regression": logreg_scores}

    metrics = evaluate(y_te, amount_te, test_scores, review_t, block_t, len(TEST_DAYS))
    for name, scores in baselines.items():
        b = at_budget(y_te, amount_te, scores, ALERT_RATE)
        metrics[f"{name}_recall_at_budget"] = b["recall"]
        metrics[f"{name}_value_at_budget"] = b["value_caught"]
        metrics[f"{name}_pr_auc"] = average_precision_score(y_te, scores)
    metrics |= {
        "review_threshold": review_t,
        "block_threshold": block_t,
        "best_iteration": int(clf.best_iteration),
        "n_train": len(tr),
        "n_valid": len(va),
        "n_test": len(te),
        "n_test_fraud": int(y_te.sum()),
    }
    metrics = {k: round(float(v), 6) for k, v in metrics.items()}

    # Keep only the trees up to the best round, so the served model is the one measured.
    booster = clf.get_booster()[: clf.best_iteration + 1]
    meta = ModelMetadata(
        version=datetime.now(UTC).strftime("%Y%m%d-%H%M%S"),
        feature_names=names,
        review_threshold=round(review_t, 6),
        block_threshold=round(block_t, 6),
        trained_on=f"{source} ({feature_set} features)",
        metrics=metrics,
    )
    model = FraudModel(booster, meta)

    audit_result = None
    if audit and feature_set == "full":
        audit_result = leakage_audit(tr, va, te, x_tr, x_va, x_te, y_tr, y_va, y_te, test_scores)
    report = build_report(
        clf.evals_result(),
        int(clf.best_iteration),
        y_te,
        amount_te,
        {"xgboost": test_scores, **baselines},
        metrics,
        model,
        te,
        audit_result,
    )
    _log_to_mlflow(metrics, report, source, feature_set)

    valid_decisions = model.decisions(valid_scores)
    artefacts = {
        # Drift is measured against the validation days: out-of-sample scores.
        "reference": build_reference(x_va, valid_scores, valid_decisions),
        # Unseen test days, replayed by the demo and the daily monitoring job.
        "holdout": te[[*TRANSACTION_COLUMNS, "day", TARGET]],
    }
    return model, report, artefacts


# ── Report (chart data for the demo page and README) ─────────────────────────


def _pr_points(y, scores) -> list[list[float]]:
    """Precision at each recall level 0%, 1%, ... 100% (the best precision reachable
    at that recall or more): evenly spread along the curve, ready to chart."""
    precision, recall, _ = precision_recall_curve(y, scores)
    out = []
    for level in np.linspace(0, 1, 101):
        reachable = precision[recall >= level - 1e-12]
        out.append([round(float(level), 2), round(float(reachable.max()), 4)])
    return out


def build_report(evals, best_iteration, y_te, amount_te, test_scores, metrics, model, te, audit):
    train_curve, valid_curve = evals["validation_0"], evals["validation_1"]
    rates = [0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
    budget = {
        name: [at_budget(y_te, amount_te, s, r) for r in rates] for name, s in test_scores.items()
    }
    # Mean |SHAP| per feature on a sample of test transactions and on the test fraud.
    sample = pd.concat(
        [
            te[te[TARGET] == 1],
            te[te[TARGET] == 0].sample(
                min(5000, int((te[TARGET] == 0).sum())), random_state=RANDOM_SEED
            ),
        ]
    )
    names = model.metadata.feature_names
    x = build_features(sample)[names].to_numpy(np.float32)
    contribs = model.booster.predict(xgb.DMatrix(x, feature_names=names), pred_contribs=True)
    contribs = contribs[:, :-1]
    importance = sorted(
        (
            {
                "feature": n,
                "description": FEATURE_DESCRIPTIONS[n],
                "mean_abs_shap": round(float(v), 4),
            }
            for n, v in zip(names, np.abs(contribs).mean(axis=0), strict=True)
        ),
        key=lambda d: -d["mean_abs_shap"],
    )
    hours = ((te["step"] - 1) % 24).to_numpy()
    by_hour = [
        {
            "hour": h,
            "n": int((hours == h).sum()),
            "fraud": int(y_te[hours == h].sum()),
        }
        for h in range(24)
    ]
    return {
        "summary": {
            "n_train": int(metrics["n_train"]),
            "n_valid": int(metrics["n_valid"]),
            "n_test": int(metrics["n_test"]),
            "n_test_fraud": int(metrics["n_test_fraud"]),
            "fraud_rate": metrics["fraud_rate"],
            "alert_budget": ALERT_RATE,
            "test_alert_rate": metrics["alert_rate"],
            "test_recall": metrics["recall"],
            "best_iteration": best_iteration,
            "review_threshold": metrics["review_threshold"],
            "block_threshold": metrics["block_threshold"],
        },
        "training": {
            "rounds": list(range(1, len(train_curve["aucpr"]) + 1)),
            "train_pr_auc": [round(v, 4) for v in train_curve["aucpr"]],
            "valid_pr_auc": [round(v, 4) for v in valid_curve["aucpr"]],
            "best_round": best_iteration + 1,
        },
        "pr": {
            name: {
                "pr_auc": round(float(average_precision_score(y_te, s)), 4),
                "points": _pr_points(y_te, s),
            }
            for name, s in test_scores.items()
        },
        "budget": {
            "rates": rates,
            "chosen": ALERT_RATE,
            **{
                name: {
                    "recall": [round(b["recall"], 4) for b in rows],
                    "value_caught": [round(b["value_caught"], 4) for b in rows],
                    "precision": [round(b["precision"], 4) for b in rows],
                }
                for name, rows in budget.items()
            },
        },
        "importance": importance,
        "by_hour": by_hour,
        "leakage_audit": audit,
    }


def _log_to_mlflow(metrics: dict, report: dict, source: str, feature_set: str) -> None:
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; skipping experiment tracking")
        return
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("fraud-detection")
    with mlflow.start_run():
        mlflow.log_params(
            {**XGB_PARAMS, "data_source": source, "features": feature_set, "alert_rate": ALERT_RATE}
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict(report, "report.json")


def save_all(
    model: FraudModel, report: dict, artefacts: dict, output: Path, recipients: pd.DataFrame
) -> None:
    model.save(output)
    (output / "report.json").write_text(json.dumps(report, separators=(",", ":")))
    (output / REFERENCE_FILE).write_text(json.dumps(artefacts["reference"]))
    artefacts["holdout"].to_csv(output / HOLDOUT_FILE, index=False)
    build_store(recipients, output / STORE_FILE)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="train on generated data")
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="full")
    parser.add_argument("--challenger", action="store_true", help="save to models/challenger")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or (MODEL_DIR / "challenger" if args.challenger else MODEL_DIR)

    if args.synthetic:
        from fraud_detection.data import make_synthetic, prepare

        tx, recipients = prepare(make_synthetic())
        source = "synthetic"
    else:
        if not TRANSACTIONS_FILE.exists():
            raise SystemExit("Run `make data` first (needs the PaySim CSV in data/raw/).")
        tx = pd.read_csv(TRANSACTIONS_FILE)
        recipients = pd.read_csv(RECIPIENTS_FILE)
        source = "paysim"
    log.info("Training on %s: %d transfers and cash-outs", source, len(tx))
    model, report, artefacts = train(tx, source, args.features)
    save_all(model, report, artefacts, output, recipients)
    log.info("Saved model %s to %s", model.metadata.version, output)
    print(
        json.dumps(
            {"metrics": model.metadata.metrics, "leakage_audit": report["leakage_audit"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
