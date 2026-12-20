"""FastAPI service that scores mobile-money transactions for fraud.

Run locally:  uvicorn fraud_detection.api:app --reload
Docs:         http://localhost:8000/docs

The demo page is hosted elsewhere (fraud.dckennedy.co.za) and calls this API across
origins: ALLOWED_ORIGINS lists the sites that may do that.
"""

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fraud_detection import __version__
from fraud_detection.config import HOLDOUT_FILE, MODEL_DIR, SCORED_TYPES, TARGET
from fraud_detection.features import TRANSACTION_COLUMNS, build_features
from fraud_detection.model import FraudModel
from fraud_detection.monitoring import (
    DashboardCache,
    ScoreLog,
    build_dashboard,
    load_reference,
    score_log_from_env,
)
from fraud_detection.store import STORE_FILE, RecipientStore

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
state: dict = {}
# Score log for monitoring: on when MONITORING_DB is set (Docker), off otherwise.
score_log: ScoreLog | None = score_log_from_env()
dashboard_cache = DashboardCache(ttl_seconds=300)
_load_lock = threading.Lock()


def load() -> dict:
    """Model, recipient store and replay data: loaded once, on startup or first use."""
    with _load_lock:
        if "model" not in state:
            model_dir = Path(MODEL_DIR)
            state["model"] = FraudModel.load(model_dir)
            state["store"] = RecipientStore(model_dir / STORE_FILE)
            holdout = model_dir / HOLDOUT_FILE
            if holdout.exists():
                replay = pd.read_csv(holdout)
                state["replay"] = replay
                state["replay_steps"] = np.sort(replay["step"].unique())
    return state


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load()
    except FileNotFoundError:
        log.warning("No model in %s; /health reports degraded", MODEL_DIR)
    yield
    state.clear()


app = FastAPI(
    title="Fraud Detection API",
    description="Fraud score, allow / review / block decision and reasons for a "
    "mobile-money transaction, using the recipient's history from a feature store.",
    version=__version__,
    lifespan=lifespan,
)

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "https://fraud.dckennedy.co.za").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Per-client limits: the API is public and runs on a home PC.
LIMITS = {
    "score": int(os.environ.get("SCORE_LIMIT_PER_MINUTE", "60")),
    "replay": int(os.environ.get("REPLAY_LIMIT_PER_MINUTE", "120")),
}
_recent: dict[tuple[str, str], deque] = defaultdict(deque)
_rate_lock = threading.Lock()


def client_ip(request: Request) -> str:
    # Behind a proxy (Tailscale Funnel), the caller's address is in X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_rate_limit(request: Request, kind: str) -> None:
    now = time.monotonic()
    with _rate_lock:
        times = _recent[(kind, client_ip(request))]
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= LIMITS[kind]:
            raise HTTPException(429, "Too many requests, please wait a minute")
        times.append(now)


def get_state() -> dict:
    try:
        return load()
    except FileNotFoundError as exc:
        raise HTTPException(503, "Model not available") from exc


# ── Schemas ──────────────────────────────────────────────────────────────────


class Transaction(BaseModel):
    type: Literal["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]
    amount: float = Field(..., gt=0, le=1e8, description="Amount (simulation currency)")
    step: int = Field(
        ..., ge=1, le=10_000, description="Hour of the simulation (1 = first hour of day 0)"
    )
    recipient: str = Field(
        ..., min_length=1, max_length=20, description="Receiving account, e.g. C1234567"
    )
    recipient_balance: float = Field(
        0.0, ge=0, description="Recipient's balance before this transaction"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "type": "TRANSFER",
                "amount": 850000,
                "step": 340,
                "recipient": "C1234567890",
                "recipient_balance": 0,
            }
        }
    }


class Reason(BaseModel):
    feature: str
    description: str
    value: float
    display: str = Field(..., description="The value, as a person would read it")
    impact: float = Field(..., description="Contribution to the score (log-odds, SHAP)")


class RecipientHistory(BaseModel):
    known: bool
    payments_received: int
    amount_received: float
    transfers_received: int
    last_received_step: int | None


class ScoreResponse(BaseModel):
    fraud_score: float = Field(..., description="0 (normal) to 1 (almost certainly fraud)")
    decision: str = Field(..., description="allow, review (fraud team) or block")
    reasons: list[Reason] = Field(..., description="Top factors that raised the score")
    recipient_history: RecipientHistory
    model_version: str


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/health")
def health() -> dict:
    try:
        load()
    except FileNotFoundError:
        return {"status": "degraded", "model_loaded": False}
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
def model_info() -> dict:
    meta = get_state()["model"].metadata
    return {
        "version": meta.version,
        "trained_on": meta.trained_on,
        "features": meta.feature_names,
        "review_threshold": meta.review_threshold,
        "block_threshold": meta.block_threshold,
        "metrics": meta.metrics,
    }


@app.get("/model-info.json", include_in_schema=False)
def model_info_file() -> dict:
    """Same as /model-info; the static site carries a saved copy of this file."""
    return model_info()


@app.post("/score", response_model=ScoreResponse)
def score(tx: Transaction, request: Request) -> ScoreResponse:
    check_rate_limit(request, "score")
    s = get_state()
    model: FraudModel = s["model"]
    history = s["store"].lookup(tx.recipient)
    last = history["recipient_last_step"]
    recipient = RecipientHistory(
        known=history["recipient_n_prior"] > 0,
        payments_received=int(history["recipient_n_prior"]),
        amount_received=round(float(history["recipient_amount_prior"]), 2),
        transfers_received=int(history["recipient_transfers_prior"]),
        last_received_step=None if np.isnan(last) else int(last),
    )
    if tx.type not in SCORED_TYPES:
        # Fraud only ever moves money out by transfer or cash-out.
        return ScoreResponse(
            fraud_score=0.0,
            decision="allow",
            reasons=[],
            recipient_history=recipient,
            model_version=model.metadata.version,
        )
    frame = pd.DataFrame(
        [
            {
                "type": tx.type,
                "amount": tx.amount,
                "step": tx.step,
                "recipient_balance": tx.recipient_balance,
                **history,
            }
        ]
    )[TRANSACTION_COLUMNS]
    scores, reasons = model.explain(frame)
    value = float(scores[0])
    decision = model.decision(value)
    if score_log is not None:
        try:
            score_log.append(
                build_features(frame),
                [value],
                [decision],
                [tx.amount],
                "demo",
                model.metadata.version,
            )
        except Exception:  # monitoring must never break scoring
            log.exception("Could not log score")
    return ScoreResponse(
        fraud_score=round(value, 4),
        decision=decision,
        reasons=reasons[0],
        recipient_history=recipient,
        model_version=model.metadata.version,
    )


@app.get("/replay")
def replay(request: Request, hour: int = Query(0, ge=0, description="Test hour, from 0")) -> dict:
    """Score one hour of the unseen test days, as the live system would have seen it:
    what was allowed, sent for review or blocked, and how much fraud that caught."""
    check_rate_limit(request, "replay")
    s = get_state()
    if "replay" not in s:
        raise HTTPException(404, "No replay data on this server")
    steps = s["replay_steps"]
    step = int(steps[hour % len(steps)])
    rows = s["replay"][s["replay"]["step"] == step].reset_index(drop=True)
    model: FraudModel = s["model"]
    scores = model.score(rows)
    decisions = model.decisions(scores)
    fraud = rows[TARGET].to_numpy() == 1
    amount = rows["amount"].to_numpy()
    alerted = decisions != "allow"

    alert_idx = np.where(alerted)[0]
    alert_idx = alert_idx[np.argsort(-scores[alert_idx])]
    _, reasons = model.explain(rows.iloc[alert_idx]) if len(alert_idx) else (None, [])
    alerts = [
        {
            "type": rows.at[i, "type"],
            "amount": round(float(amount[i]), 2),
            "score": round(float(scores[i]), 4),
            "decision": decisions[i],
            "is_fraud": bool(fraud[i]),
            "reasons": [f"{r['description']}: {r['display']}" for r in why[:2]],
        }
        for i, why in zip(alert_idx, reasons, strict=True)
    ]
    missed_idx = np.where(fraud & ~alerted)[0]
    rng = np.random.default_rng(step)
    sample = rng.choice(len(rows), size=min(12, len(rows)), replace=False)
    return {
        "hour": int(hour % len(steps)),
        "hours": int(len(steps)),
        "step": step,
        "day": int((step - 1) // 24),
        "hour_of_day": int((step - 1) % 24),
        "n": int(len(rows)),
        "allowed": int((decisions == "allow").sum()),
        "reviewed": int((decisions == "review").sum()),
        "blocked": int((decisions == "block").sum()),
        "fraud_n": int(fraud.sum()),
        "fraud_value": round(float(amount[fraud].sum()), 2),
        "caught": int((fraud & alerted).sum()),
        "caught_value": round(float(amount[fraud & alerted].sum()), 2),
        "missed": int((fraud & ~alerted).sum()),
        "missed_value": round(float(amount[fraud & ~alerted].sum()), 2),
        "false_alerts": int((~fraud & alerted).sum()),
        "alerts": alerts,
        "missed_fraud": [
            {
                "type": rows.at[i, "type"],
                "amount": round(float(amount[i]), 2),
                "score": round(float(scores[i]), 4),
            }
            for i in missed_idx
        ],
        "ticker": [
            {
                "type": rows.at[int(i), "type"],
                "amount": round(float(amount[i]), 2),
                "score": round(float(scores[i]), 4),
                "decision": decisions[i],
            }
            for i in sample
        ],
    }


@app.get("/report.json", include_in_schema=False)
def report() -> FileResponse:
    """Chart data from the training run."""
    path = Path(MODEL_DIR) / "report.json"
    if not path.exists():
        raise HTTPException(404, "No training report")
    return FileResponse(path, media_type="application/json")


@app.get("/monitoring.json", include_in_schema=False)
def monitoring() -> dict:
    """Data for the Model health page: drift, alert load, detection, latest review."""
    model: FraudModel = get_state()["model"]
    reference = load_reference(MODEL_DIR)
    if score_log is None or reference is None:
        raise HTTPException(404, "Monitoring is not enabled on this server")

    def compute() -> dict:
        review_path = Path(MODEL_DIR) / "review.json"
        review = json.loads(review_path.read_text()) if review_path.exists() else None
        meta = {
            "version": model.metadata.version,
            "review_threshold": model.metadata.review_threshold,
            "block_threshold": model.metadata.block_threshold,
            "metrics": model.metadata.metrics,
        }
        return build_dashboard(score_log, reference, meta, challenger=review)

    return dashboard_cache.get(compute)


# The demo UI, served from "/". Mounted last so API routes take precedence.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
