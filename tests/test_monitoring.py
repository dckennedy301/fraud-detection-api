from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from fraud_detection import api, compare, simulate
from fraud_detection.monitoring import (
    ScoreLog,
    bin_edges,
    bin_labels,
    build_dashboard,
    detection_status,
    load_reference,
    proportions,
    psi,
    status,
    worst,
)


def test_psi_basics():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=20_000)
    edges = bin_edges(ref)
    expected = proportions(ref, edges)
    assert psi(expected, proportions(rng.normal(size=5000), edges)) < 0.02
    assert psi(expected, proportions(rng.normal(1, 1, size=5000), edges)) > 0.25
    assert [status(v) for v in (None, 0.05, 0.1, 0.3)] == ["insufficient", "green", "amber", "red"]


def test_score_bins_have_a_fine_top_tail():
    scores = np.random.default_rng(1).beta(0.5, 50, size=50_000)
    edges = bin_edges(scores, tail=[0.95, 0.99, 0.995])
    assert len(edges) == 12
    assert (scores >= edges[-1]).mean() < 0.006


def test_bin_labels():
    flags = np.array([0.0, 1.0, 1.0])
    assert bin_labels("recipient_new", flags, bin_edges(flags)) == ["No", "Yes"]
    money = np.log1p(np.linspace(1_000, 2_000_000, 1000))
    labels = bin_labels("log_amount", money, bin_edges(money))
    assert labels[0].startswith("< ") and labels[-1].endswith("M")


def test_statuses():
    assert detection_status(0.3, 100, 0.6) == "red"
    assert detection_status(0.45, 100, 0.6) == "amber"
    assert detection_status(0.58, 100, 0.6) == "green"
    assert detection_status(0.1, 5, 0.6) == "insufficient"
    assert worst("green", "amber", "insufficient") == "amber"
    assert worst("green", "red") == "red"


def test_campaign_cycle():
    assert simulate.stress(0) == 0 and simulate.stress(80) == 1
    assert 0 < simulate.stress(60) < 1 and simulate.stress(110) == 0
    assert simulate.stress(200) == simulate.stress(80)


def test_campaign_raises_fraud(model_dir):
    pool = pd.read_csv(model_dir / "holdout.csv.gz")
    calm = simulate.daily_batch(pool, date(2026, 1, 5), 0)
    peak = simulate.daily_batch(pool, date(2026, 1, 5), 80)
    assert peak["is_fraud"].mean() > 2 * calm["is_fraud"].mean()


def _filled_log(model_dir, tmp_path):
    log = ScoreLog(tmp_path / "m.db")
    now = datetime(2026, 12, 20, 12, tzinfo=UTC)
    added = simulate.run_once(model_dir, log, now=now)
    return log, now, added


def test_simulation_fills_days_once(model_dir, tmp_path):
    log, now, added = _filled_log(model_dir, tmp_path)
    assert added > 0
    assert len(log.days_logged("simulated")) == simulate.BACKFILL_DAYS + 1
    assert simulate.run_once(model_dir, log, now=now) == 0
    rows = log.read(date(2000, 1, 1))
    assert (pd.to_datetime(rows["ts"]) <= now).all()
    assert rows["is_fraud"].notna().all()


def test_dashboard_catches_the_campaign(model_dir, tmp_path):
    log, now, _ = _filled_log(model_dir, tmp_path)
    model = api.FraudModel.load(model_dir)
    meta = {
        "version": model.metadata.version,
        "review_threshold": model.metadata.review_threshold,
        "block_threshold": model.metadata.block_threshold,
        "metrics": model.metadata.metrics,
    }
    d = build_dashboard(log, load_reference(model_dir), meta, today=now.date())
    assert len(d["daily"]) == 90
    assert d["daily"][-1]["fraud_n"] is None  # outcomes not known yet
    calm = d["daily"][10]
    assert calm["labelled"] and calm["alert_rate"] is not None
    # Peak of the campaign: far more alerts than the team's budget.
    assert d["latest_window"]["alert_load"] > 1.5
    assert d["alert_status"] in {"amber", "red"}
    assert d["status"] == worst(d["drift_status"], d["alert_status"], d["detection_status"])
    assert d["variables"][0]["name"] == "score"


def test_monitoring_endpoint(model_dir, tmp_path, monkeypatch):
    log, _, _ = _filled_log(model_dir, tmp_path)
    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    monkeypatch.setattr(api, "score_log", log)
    monkeypatch.setattr(api, "dashboard_cache", api.DashboardCache(0))
    api.state.clear()
    with _client() as c:
        body = c.get("/monitoring.json").json()
    api.state.clear()
    assert body["totals"]["simulated"] > 0 and "variables" in body


def _client():
    from fastapi.testclient import TestClient

    return TestClient(api.app)


def test_review_and_promote(model_dir, basic_dir, tmp_path):
    import shutil

    champion = tmp_path / "models"
    shutil.copytree(basic_dir, champion)
    shutil.copytree(model_dir, champion / "challenger")
    result = compare.review(champion, champion / "challenger")
    assert len(result["checks"]) == 6
    assert result["decision"] in {"promote", "keep champion"}
    archive = compare.promote(champion, champion / "challenger", result)
    assert (archive / "model.json").exists()
    assert api.FraudModel.load(champion).metadata.version == result["challenger"]["version"]
    assert (champion / "review.json").exists()
    assert timedelta(0) <= datetime.now(UTC) - datetime.fromisoformat(result["reviewed_at"])
