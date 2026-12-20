"""Production monitoring: log every score, watch drift, alert load and detection.

Three questions, from the score log:

1. Has the traffic changed? Population stability index (PSI) of the score and every
   feature against the validation sample the model was signed off on:

       PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)

   Below 0.10 stable, 0.10-0.25 worth investigating, above 0.25 a significant shift.
   The score gets extra bins in its top tail (riskiest 5%, 1%, 0.5%): a fraud wave
   changes the tail long before it moves the deciles.
2. Can the fraud team keep up? Alerts per day against the alert budget.
3. Is the model still catching fraud? Confirmed fraud only becomes known days later
   (chargebacks, victim reports), so detection is measured on days at least
   LABEL_DELAY_DAYS old.

Uses only NumPy, pandas and the standard library, so it runs inside the API image.
"""

import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.config import ALERT_RATE
from fraud_detection.features import FEATURE_DESCRIPTIONS, FEATURES

REFERENCE_FILE = "reference.json"
PSI_AMBER = 0.10
PSI_RED = 0.25
N_BINS = 10
SCORE_TAIL = [0.95, 0.99, 0.995]  # extra score quantiles, where fraud lives
WINDOW_DAYS = 7  # PSI is measured on a rolling week of transactions
HISTORY_DAYS = 90  # days shown on the dashboard
MIN_WINDOW_SIZE = 1000  # below this a PSI is too noisy to report
LABEL_DELAY_DAYS = 3  # fraud is confirmed this long after the transaction
ALERT_LOAD_AMBER = 1.25  # alerts per day vs budget
ALERT_LOAD_RED = 2.0
DETECTION_DROP_AMBER = 0.10  # fraud caught vs the model's test result, in points
DETECTION_DROP_RED = 0.20
MIN_LABELLED_FRAUD = 30  # confirmed cases needed to judge detection
EPS = 1e-4  # stands in for an empty bin, so the log is defined

# How each variable's bins are labelled on the dashboard.
MONEY = {"log_amount", "recipient_log_amount_prior", "recipient_log_balance"}


# ── PSI ──────────────────────────────────────────────────────────────────────


def bin_edges(values: np.ndarray, n_bins: int = N_BINS, tail: list[float] | None = None):
    """Inner cut points at reference quantiles; one bin per value for features with
    few distinct values (yes/no flags, small counts)."""
    values = np.asarray(values, dtype=float)
    distinct = np.unique(values)
    if len(distinct) <= n_bins:
        return ((distinct[:-1] + distinct[1:]) / 2).round(8).tolist()
    qs = list(np.linspace(0, 1, n_bins + 1)[1:-1]) + list(tail or [])
    return np.unique(np.quantile(values, qs).round(8)).tolist()


def proportions(values: Iterable[float], edges: list[float]) -> np.ndarray:
    values = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, float)
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(counts.sum(), 1)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float | None) -> str:
    if value is None:
        return "insufficient"
    if value >= PSI_RED:
        return "red"
    if value >= PSI_AMBER:
        return "amber"
    return "green"


def detection_status(rate: float | None, n: int | None, expected: float | None) -> str:
    if rate is None or expected is None or (n or 0) < MIN_LABELLED_FRAUD:
        return "insufficient"
    drop = expected - rate
    if drop >= DETECTION_DROP_RED:
        return "red"
    if drop >= DETECTION_DROP_AMBER:
        return "amber"
    return "green"


def worst(*statuses: str) -> str:
    order = ["red", "amber", "green", "insufficient"]
    return min(statuses, key=order.index)


def alert_status(load: float | None) -> str:
    if load is None:
        return "insufficient"
    if load >= ALERT_LOAD_RED:
        return "red"
    if load >= ALERT_LOAD_AMBER:
        return "amber"
    return "green"


# ── Reference profile (saved next to the model at training time) ─────────────


def build_reference(features: pd.DataFrame, scores: np.ndarray, decisions: np.ndarray) -> dict:
    profile = {"score": _profile("score", scores, tail=SCORE_TAIL)}
    profile |= {name: _profile(name, features[name].to_numpy()) for name in FEATURES}
    return {
        "sample": "validation",
        "n": int(len(scores)),
        "alert_rate": round(float(np.isin(decisions, ["review", "block"]).mean()), 5),
        "block_rate": round(float((decisions == "block").mean()), 5),
        "mean_score": round(float(np.mean(scores)), 6),
        "variables": profile,
    }


def _profile(name: str, values: np.ndarray, tail: list[float] | None = None) -> dict:
    edges = bin_edges(values, tail=tail)
    return {
        "edges": edges,
        "labels": bin_labels(name, values, edges),
        "expected": proportions(values, edges).round(6).tolist(),
    }


def _fmt(name: str, x: float) -> str:
    if name == "score":
        return f"{100 * x:.2g}%"
    if name in MONEY:
        v = float(np.expm1(x))
        if v >= 1e6:
            return f"{v / 1e6:.3g}M"
        return f"{v / 1e3:.3g}k" if v >= 1e3 else f"{v:.0f}"
    return f"{x:.4g}"


def bin_labels(name: str, values: np.ndarray, edges: list[float]) -> list[str]:
    distinct = np.unique(np.asarray(values, dtype=float))
    if len(distinct) <= N_BINS:
        if set(distinct) <= {0.0, 1.0}:
            return ["No", "Yes"][: len(distinct)]
        names = [f"{v:g}" for v in distinct]
        return names[:-1] + [names[-1] + "+"]
    inner = [f"{_fmt(name, a)}–{_fmt(name, b)}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return [f"< {_fmt(name, edges[0])}", *inner, f"≥ {_fmt(name, edges[-1])}"]


def load_reference(model_dir: Path) -> dict | None:
    path = Path(model_dir) / REFERENCE_FILE
    return json.loads(path.read_text()) if path.exists() else None


# ── Score log (SQLite) ───────────────────────────────────────────────────────

LOG_COLUMNS = ["score", "decision", "amount", "is_fraud", *FEATURES]
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,              -- UTC timestamp, ISO 8601
    day TEXT NOT NULL,             -- UTC date of the transaction
    source TEXT NOT NULL,          -- 'demo' (a visitor) or 'simulated' (daily job)
    model_version TEXT NOT NULL,
    score REAL NOT NULL,
    decision TEXT NOT NULL,
    amount REAL NOT NULL,
    is_fraud INTEGER,              -- confirmed outcome; NULL when unknown (visitors)
    {", ".join(f"{c} REAL NOT NULL" for c in FEATURES)}
);
CREATE INDEX IF NOT EXISTS scores_day_source ON scores (day, source);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class ScoreLog:
    """Append-only log of scored transactions: model inputs, score and decision.
    No account numbers, IP addresses or other personal data."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=10)
        con.execute("PRAGMA journal_mode=WAL")  # the API and the daily job share the file
        return con

    def append(
        self,
        features: pd.DataFrame,
        scores: np.ndarray,
        decisions: Iterable[str],
        amounts: Iterable[float],
        source: str,
        model_version: str,
        is_fraud: Iterable[int | None] | None = None,
        timestamps: list[datetime] | None = None,
    ) -> None:
        n = len(features)
        timestamps = timestamps or [datetime.now(UTC)] * n
        labels = list(is_fraud) if is_fraud is not None else [None] * n
        rows = [
            (
                ts.isoformat(timespec="seconds"),
                ts.date().isoformat(),
                source,
                model_version,
                float(s),
                d,
                float(a),
                None if y is None else int(y),
                *(float(v) for v in row),
            )
            for ts, s, d, a, y, row in zip(
                timestamps,
                scores,
                decisions,
                amounts,
                labels,
                features[FEATURES].itertuples(index=False),
                strict=True,
            )
        ]
        cols = ["ts", "day", "source", "model_version", *LOG_COLUMNS]
        sql = f"INSERT INTO scores ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
        with self._lock, self._connect() as con:
            con.executemany(sql, rows)

    def days_logged(self, source: str) -> set[str]:
        with self._connect() as con:
            rows = con.execute("SELECT DISTINCT day FROM scores WHERE source = ?", (source,))
            return {r[0] for r in rows}

    def get_meta(self, key: str) -> str | None:
        with self._connect() as con:
            row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._connect() as con:
            con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    def read(self, since: date) -> pd.DataFrame:
        with self._connect() as con:
            return pd.read_sql_query(
                "SELECT * FROM scores WHERE day >= ? ORDER BY ts", con, params=(since.isoformat(),)
            )


def score_log_from_env() -> ScoreLog | None:
    """Logging is on when MONITORING_DB is set (Docker sets it); off in tests and dev."""
    path = os.environ.get("MONITORING_DB")
    return ScoreLog(path) if path else None


# ── Dashboard data ───────────────────────────────────────────────────────────


def _alerted(rows: pd.DataFrame) -> pd.Series:
    return rows["decision"].isin(["review", "block"])


def _detection(rows: pd.DataFrame) -> dict:
    """Of the confirmed fraud in these rows, how much was alerted (count and value)."""
    fraud = rows[rows["is_fraud"] == 1]
    if not len(fraud):
        return {"fraud_n": 0, "detection_rate": None, "value_caught": None}
    caught = _alerted(fraud)
    return {
        "fraud_n": int(len(fraud)),
        "detection_rate": round(float(caught.mean()), 4),
        "value_caught": round(float(fraud.loc[caught, "amount"].sum() / fraud["amount"].sum()), 4),
    }


def build_dashboard(
    log: ScoreLog,
    reference: dict,
    model_meta: dict,
    today: date | None = None,
    challenger: dict | None = None,
) -> dict:
    """Everything the Model health page shows, from the score log."""
    today = today or datetime.now(UTC).date()
    start = today - timedelta(days=HISTORY_DAYS - 1)
    df = log.read(start - timedelta(days=WINDOW_DAYS))
    sim = df[df["source"] == "simulated"]
    demo = df[df["source"] == "demo"]
    labels_until = (today - timedelta(days=LABEL_DELAY_DAYS)).isoformat()
    ref_score = reference["variables"]["score"]

    daily = []
    for i in range(HISTORY_DAYS):
        d = start + timedelta(days=i)
        key = d.isoformat()
        rows = sim[sim["day"] == key]
        window = sim[
            (sim["day"] > (d - timedelta(days=WINDOW_DAYS)).isoformat()) & (sim["day"] <= key)
        ]
        score_psi = None
        if len(window) >= MIN_WINDOW_SIZE:
            score_psi = round(
                psi(ref_score["expected"], proportions(window["score"], ref_score["edges"])), 4
            )
        n = len(rows)
        entry = {
            "day": key,
            "n": n,
            "demo_n": int((demo["day"] == key).sum()),
            "alert_rate": round(float(_alerted(rows).mean()), 5) if n else None,
            "block_rate": round(float((rows["decision"] == "block").mean()), 5) if n else None,
            "score_psi": score_psi,
            "labelled": key <= labels_until,
        }
        # Detection over the week ending this day: daily fraud counts are small.
        entry |= (
            _detection(window)
            if key <= labels_until
            else {
                "fraud_n": None,
                "detection_rate": None,
                "value_caught": None,
            }
        )
        daily.append(entry)

    latest = sim[sim["day"] > (today - timedelta(days=WINDOW_DAYS)).isoformat()]
    variables = []
    if len(latest) >= MIN_WINDOW_SIZE:
        columns = {"score": latest["score"]} | {name: latest[name] for name in FEATURES}
        for name, values in columns.items():
            ref = reference["variables"][name]
            actual = proportions(values.to_numpy(), ref["edges"])
            value = round(psi(ref["expected"], actual), 4)
            variables.append(
                {
                    "name": name,
                    "label": "Fraud score" if name == "score" else FEATURE_DESCRIPTIONS[name],
                    "psi": value,
                    "status": status(value),
                    "labels": ref["labels"],
                    "expected": ref["expected"],
                    "actual": actual.round(4).tolist(),
                }
            )
        variables.sort(key=lambda v: (v["name"] != "score", -v["psi"]))

    alert_rate = float(_alerted(latest).mean()) if len(latest) else None
    load = alert_rate / reference["alert_rate"] if alert_rate is not None else None
    # Detection over the latest labelled week (labels arrive LABEL_DELAY_DAYS late).
    labelled_week = sim[
        (sim["day"] <= labels_until)
        & (sim["day"] > (today - timedelta(days=LABEL_DELAY_DAYS + WINDOW_DAYS)).isoformat())
    ]
    detected = _detection(labelled_week)
    expected = model_meta["metrics"].get("recall")
    drift = status(variables[0]["psi"]) if variables else "insufficient"
    alerts = alert_status(load)
    detection = detection_status(detected["detection_rate"], detected["fraud_n"], expected)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "today": today.isoformat(),
        "model": {
            "version": model_meta["version"],
            "review_threshold": model_meta["review_threshold"],
            "block_threshold": model_meta["block_threshold"],
            "pr_auc": model_meta["metrics"].get("pr_auc"),
            "recall_at_budget": model_meta["metrics"].get("recall"),
        },
        "thresholds": {
            "amber": PSI_AMBER,
            "red": PSI_RED,
            "window_days": WINDOW_DAYS,
            "label_delay_days": LABEL_DELAY_DAYS,
            "alert_budget": ALERT_RATE,
            "alert_load_amber": ALERT_LOAD_AMBER,
            "alert_load_red": ALERT_LOAD_RED,
            "detection_drop_amber": DETECTION_DROP_AMBER,
            "detection_drop_red": DETECTION_DROP_RED,
        },
        "reference": {
            key: reference[key] for key in ("sample", "n", "alert_rate", "block_rate", "mean_score")
        },
        "status": worst(drift, alerts, detection),
        "drift_status": drift,
        "alert_status": alerts,
        "detection_status": detection,
        "drifting_features": [v["label"] for v in variables[1:] if v["status"] == "red"],
        "latest_window": {
            "from": (today - timedelta(days=WINDOW_DAYS - 1)).isoformat(),
            "to": today.isoformat(),
            "n": int(len(latest)),
            "alert_rate": round(alert_rate, 5) if alert_rate is not None else None,
            "alert_load": round(load, 2) if load is not None else None,
            "mean_score": round(float(latest["score"].mean()), 6) if len(latest) else None,
        },
        "labelled_week": {
            "to": labels_until,
            "expected_detection_rate": expected,
            **detected,
        },
        "totals": {"simulated": int(len(sim)), "demo": int(len(demo))},
        "daily": daily,
        "variables": variables,
        "challenger": challenger,
    }


class DashboardCache:
    """The dashboard is computed from a few hundred thousand rows: cache it."""

    def __init__(self, ttl_seconds: int = 300):
        self.ttl = ttl_seconds
        self._value: dict | None = None
        self._at = 0.0
        self._lock = threading.Lock()

    def get(self, compute) -> dict:
        with self._lock:
            if self._value is None or time.monotonic() - self._at > self.ttl:
                self._value = compute()
                self._at = time.monotonic()
            return self._value
