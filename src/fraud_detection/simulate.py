"""Daily scoring job: a stream of transactions for the monitoring dashboard.

The demo gets too few real visitors to monitor, so this job plays the part of a
payment provider's daily traffic. Each day it draws transfers and cash-outs from the
held-out test days (transactions the model never saw), scores them with the live
model and writes them to the score log, with their confirmed outcome (the dashboard
only uses outcomes once they are LABEL_DELAY_DAYS old, as chargebacks would arrive).

To give the monitoring something real to catch, the traffic follows a planned 120-day
cycle with a fraud campaign in it:

    days   0-54   normal traffic
    days  55-74   a fraud campaign builds: more fraud, and fraud that blends in,
                  sent during business hours in mid-sized amounts (10k-500k), where
                  the model is weakest (it catches most night-time and very large
                  fraud, but about a third of daytime fraud)
    days  75-89   peak of the campaign
    days  90-104  the campaign is shut down
    days 105-119  normal again, then the cycle repeats

Only the mix changes (transactions are re-weighted, never edited), so every simulated
transaction is a real one from the data.

Usage:
    python -m fraud_detection.simulate            # fill in any missing days up to today
    python -m fraud_detection.simulate --daemon   # keep running; check every hour (Docker)
"""

import argparse
import logging
import os
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.config import HOLDOUT_FILE, MODEL_DIR, TARGET
from fraud_detection.features import TRANSACTION_COLUMNS, build_features
from fraud_detection.model import FraudModel
from fraud_detection.monitoring import HISTORY_DAYS, ScoreLog

log = logging.getLogger(__name__)

CYCLE_DAYS = 120
BACKFILL_DAYS = 89  # on first run, fill the 90-day chart: normal, then the campaign
DAILY_VOLUME = 3000
CAMPAIGN_FRAUD = 1.6  # peak: ~5x more fraud overall (log scale)
CAMPAIGN_DAYTIME = 1.5  # ...~4.5x more again during business hours (09:00-20:59)
CAMPAIGN_MID_AMOUNT = 1.0  # ...and ~2.7x more again for amounts of 10k-500k


def stress(day_index: int) -> float:
    """0 = normal traffic, 1 = peak of the fraud campaign."""
    d = day_index % CYCLE_DAYS
    if d < 55 or d >= 105:
        return 0.0
    if d < 75:
        return (d - 55) / 20
    if d < 90:
        return 1.0
    return 1 - (d - 90) / 15


def campaign_weights(pool: pd.DataFrame, level: float) -> np.ndarray:
    fraud = pool[TARGET].to_numpy() == 1
    hour = (pool["step"].to_numpy() - 1) % 24
    daytime = (hour >= 9) & (hour <= 20)
    mid = (pool["amount"].to_numpy() >= 1e4) & (pool["amount"].to_numpy() <= 5e5)
    boost = CAMPAIGN_FRAUD + CAMPAIGN_DAYTIME * daytime + CAMPAIGN_MID_AMOUNT * mid
    return np.where(fraud, np.exp(level * boost), 1.0)


def daily_batch(pool: pd.DataFrame, day: date, day_index: int) -> pd.DataFrame:
    rng = np.random.default_rng(day.toordinal())  # same day, same transactions
    weekend = day.weekday() >= 5
    n = int(rng.poisson(DAILY_VOLUME * (0.8 if weekend else 1.0)))
    weights = campaign_weights(pool, stress(day_index))
    idx = rng.choice(len(pool), size=n, replace=True, p=weights / weights.sum())
    return pool.iloc[idx].reset_index(drop=True)


def timestamps_for(batch: pd.DataFrame, day: date, now: datetime) -> list[datetime]:
    """At the transaction's own hour of day (the model uses it), random minute."""
    rng = np.random.default_rng(day.toordinal() + 1)
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    hours = ((batch["step"] - 1) % 24).to_numpy()
    seconds = hours * 3600 + rng.integers(0, 3600, len(batch))
    return [min(start + timedelta(seconds=int(s)), now) for s in seconds]


def run_once(model_dir: Path, score_log: ScoreLog, now: datetime | None = None) -> int:
    """Score every day that is missing from the log, up to today. Returns rows added."""
    now = now or datetime.now(UTC)
    today = now.date()
    model = FraudModel.load(model_dir)
    pool = pd.read_csv(Path(model_dir) / HOLDOUT_FILE)[[*TRANSACTION_COLUMNS, TARGET]]

    start = score_log.get_meta("scenario_start")
    if start is None:
        start = (today - timedelta(days=BACKFILL_DAYS)).isoformat()
        score_log.set_meta("scenario_start", start)
    scenario_start = date.fromisoformat(start)

    done = score_log.days_logged("simulated")
    first = max(scenario_start, today - timedelta(days=HISTORY_DAYS - 1))
    added = 0
    for offset in range((today - first).days + 1):
        day = first + timedelta(days=offset)
        if day.isoformat() in done:
            continue
        batch = daily_batch(pool, day, (day - scenario_start).days)
        scores = model.score(batch)
        score_log.append(
            build_features(batch),
            scores,
            model.decisions(scores),
            batch["amount"],
            source="simulated",
            model_version=model.metadata.version,
            is_fraud=batch[TARGET],
            timestamps=timestamps_for(batch, day, now),
        )
        added += len(batch)
        log.info(
            "%s: scored %d transactions, %d fraud (campaign %.2f)",
            day,
            len(batch),
            int(batch[TARGET].sum()),
            stress((day - scenario_start).days),
        )
    return added


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon", action="store_true", help="keep running, check hourly")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--db", type=Path, default=os.environ.get("MONITORING_DB"))
    args = parser.parse_args()
    if not args.db:
        parser.error("set --db or MONITORING_DB")
    score_log = ScoreLog(args.db)
    while True:
        try:
            run_once(args.model_dir, score_log)
        except Exception:
            if not args.daemon:
                raise
            log.exception("Daily scoring run failed; will retry in an hour")
        if not args.daemon:
            break
        time.sleep(3600)


if __name__ == "__main__":
    main()
