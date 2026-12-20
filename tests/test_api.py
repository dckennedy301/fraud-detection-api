import pytest
from fastapi.testclient import TestClient

from fraud_detection import api

TX = {"type": "TRANSFER", "amount": 850000, "step": 340, "recipient": "C1", "recipient_balance": 0}


@pytest.fixture()
def client(model_dir, monkeypatch):
    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    monkeypatch.setattr(api, "score_log", None)
    api.state.clear()
    api._recent.clear()
    with TestClient(api.app) as c:
        yield c
    api.state.clear()


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/model-info").json()
    assert info["review_threshold"] <= info["block_threshold"]


def test_score(client, recipients):
    known = recipients.sort_values("n_prior").iloc[-1]
    body = client.post("/score", json=TX | {"recipient": known["account"]}).json()
    assert 0 <= body["fraud_score"] <= 1
    assert body["decision"] in {"allow", "review", "block"}
    assert body["recipient_history"]["known"]
    assert body["recipient_history"]["payments_received"] == known["n_prior"]


def test_unknown_recipient_and_unscored_types(client):
    body = client.post("/score", json=TX | {"recipient": "C-new"}).json()
    assert body["recipient_history"]["known"] is False
    payment = client.post("/score", json=TX | {"type": "PAYMENT"}).json()
    assert payment == payment | {"fraud_score": 0.0, "decision": "allow", "reasons": []}


@pytest.mark.parametrize(
    "change", [{"amount": -1}, {"type": "REFUND"}, {"step": 0}, {"recipient": ""}]
)
def test_rejects_bad_input(client, change):
    assert client.post("/score", json=TX | change).status_code == 422


def test_replay(client):
    body = client.get("/replay", params={"hour": 9}).json()
    assert body["allowed"] + body["reviewed"] + body["blocked"] == body["n"]
    assert body["caught"] + body["missed"] == body["fraud_n"]
    assert len(body["alerts"]) == body["reviewed"] + body["blocked"]
    assert body["false_alerts"] == sum(not a["is_fraud"] for a in body["alerts"])
    scores = [a["score"] for a in body["alerts"]]
    assert scores == sorted(scores, reverse=True)
    wrapped = client.get("/replay", params={"hour": body["hours"] + 9}).json()
    assert wrapped["step"] == body["step"]


def test_rate_limit(client, monkeypatch):
    monkeypatch.setitem(api.LIMITS, "score", 2)
    codes = [client.post("/score", json=TX).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_report_and_pages(client):
    assert client.get("/report.json").status_code == 200
    for page in ("/", "/monitoring.html", "/charts.js", "/base.css"):
        assert client.get(page).status_code == 200, page


def test_monitoring_off_by_default(client):
    assert client.get("/monitoring.json").status_code == 404


def test_scores_are_logged_when_enabled(client, monkeypatch, tmp_path):
    from fraud_detection.monitoring import ScoreLog

    log = ScoreLog(tmp_path / "m.db")
    monkeypatch.setattr(api, "score_log", log)
    client.post("/score", json=TX)
    client.get("/replay")  # replays are test data: not logged
    rows = log.read(__import__("datetime").date(2000, 1, 1))
    assert list(rows["source"]) == ["demo"]
    assert rows["is_fraud"].isna().all()
