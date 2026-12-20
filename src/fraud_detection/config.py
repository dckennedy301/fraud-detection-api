"""Central configuration. Paths can be overridden with environment variables."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
# PaySim (Lopez-Rojas et al., 2016), from kaggle.com/datasets/ealaxi/paysim1
RAW_FILE = DATA_DIR / "raw" / "PS_20174392719_1491204439457_log.csv"
PROCESSED_DIR = DATA_DIR / "processed"
TRANSACTIONS_FILE = PROCESSED_DIR / "transactions.csv.gz"
RECIPIENTS_FILE = PROCESSED_DIR / "recipients.csv.gz"
MODEL_DIR = Path(os.getenv("MODEL_DIR", PROJECT_ROOT / "models"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
RANDOM_SEED = 42

# ── Which part of the simulation is used ─────────────────────────────────────
# One step is one hour; the simulation covers 30 days. After day 16 normal traffic
# falls by ~95% while fraud carries on, so the fraud rate jumps 10-20x: a simulator
# artefact, not a pattern to learn. Days 2-4 have the same problem (day 2: 429
# transfers and cash-outs, 310 of them fraud). Only days 0-16 are used, minus 2-4.
LAST_STEP = 17 * 24  # end of day 16
EXCLUDED_DAYS = {2, 3, 4}
# Day 0 only builds up recipient history: every account starts the simulation with
# none, so on day 0 too many recipients look new (22% of normal payments vs ~14% after).
TRAIN_DAYS = {1, 5, 6, 7, 8, 9, 10}
VALID_DAYS = {11, 12, 13}  # early stopping and choosing the thresholds
TEST_DAYS = {14, 15, 16}  # reporting only

# Fraud only ever occurs in these two types; the others are allowed without scoring.
SCORED_TYPES = ["TRANSFER", "CASH_OUT"]
TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
TARGET = "is_fraud"

# Unseen test-day transactions, saved with the model: replayed by the demo and the
# daily monitoring job.
HOLDOUT_FILE = "holdout.csv.gz"

# ── Decision policy ──────────────────────────────────────────────────────────
# The fraud team can review about 0.5% of transfers and cash-outs (~900 alerts a day
# at this volume): the review threshold is set so alerts fit that budget.
ALERT_RATE = 0.005
# Transactions are blocked outright only where alerts are almost always fraud. The
# block line is chosen from round score levels, not fitted to the exact validation
# edge: precision can fall off a cliff just below it (clusters of normal traffic).
BLOCK_PRECISION = 0.90
BLOCK_GRID_STEP = 0.05
MIN_BLOCK_CASES = 10  # need at least this many validation frauds above the block line

# Sender balance fields are left out of the model on purpose (see the leakage audit
# in train.py and the README): in PaySim, 98% of fraud moves exactly the sender's
# whole balance and no normal transaction does, which makes detection trivial.
LEAKY_COLUMNS = ["sender_balance_before", "sender_balance_after"]
