"""Load PaySim, add each recipient's history as it stood before every transaction.

PaySim (Lopez-Rojas, Elmir & Axelsson, 2016) simulates a month of mobile-money
transactions from an African mobile-money service: 6.4 million transactions, one
step per hour. Download it from kaggle.com/datasets/ealaxi/paysim1 (free login)
and unzip it into data/raw/.

Outputs (data/processed/):
    transactions.csv.gz  transfers and cash-outs in the days used, with features inputs
    recipients.csv.gz    each account's incoming history at the end of the period:
                         the snapshot the API's feature store starts from

Usage:
    python -m fraud_detection.data
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.config import (
    EXCLUDED_DAYS,
    LAST_STEP,
    RANDOM_SEED,
    RAW_FILE,
    RECIPIENTS_FILE,
    SCORED_TYPES,
    TARGET,
    TRANSACTIONS_FILE,
)
from fraud_detection.features import TRANSACTION_COLUMNS

log = logging.getLogger(__name__)

RENAME = {
    "nameOrig": "sender",
    "oldbalanceOrg": "sender_balance_before",
    "newbalanceOrig": "sender_balance_after",
    "nameDest": "recipient",
    "oldbalanceDest": "recipient_balance",
    "newbalanceDest": "recipient_balance_after",
    "isFraud": TARGET,
}
RAW_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
}
OUTPUT_COLUMNS = [
    *TRANSACTION_COLUMNS,
    "recipient",
    "day",
    "sender_balance_before",
    "sender_balance_after",
    TARGET,
]


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=RAW_DTYPES, usecols=list(RAW_DTYPES))
    return raw[raw["step"] <= LAST_STEP].rename(columns=RENAME).reset_index(drop=True)


def recipient_history(raw: pd.DataFrame) -> pd.DataFrame:
    """For every (recipient, hour): what the recipient had received in earlier hours.

    Only strictly earlier hours count. Transactions within one hour have no order in
    PaySim, so counting same-hour ones would leak information a live system might
    not have yet."""
    per_hour = (
        raw.assign(is_transfer=(raw["type"] == "TRANSFER").astype("int32"))
        .groupby(["recipient", "step"], observed=True, sort=True)
        .agg(n=("amount", "size"), total=("amount", "sum"), transfers=("is_transfer", "sum"))
        .reset_index()
    )
    by = per_hour.groupby("recipient", sort=False)
    per_hour["recipient_n_prior"] = by["n"].cumsum() - per_hour["n"]
    per_hour["recipient_amount_prior"] = by["total"].cumsum() - per_hour["total"]
    per_hour["recipient_transfers_prior"] = by["transfers"].cumsum() - per_hour["transfers"]
    per_hour["recipient_last_step"] = by["step"].shift(1)
    return per_hour.drop(columns=["n", "total", "transfers"])


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (scored transactions with history, recipient snapshot at the end)."""
    history = recipient_history(raw)
    scored = raw[raw["type"].isin(SCORED_TYPES)].merge(history, on=["recipient", "step"])
    scored["type"] = scored["type"].astype(str)
    scored["day"] = (scored["step"] - 1) // 24
    scored = scored[~scored["day"].isin(EXCLUDED_DAYS)]
    transactions = scored[OUTPUT_COLUMNS].sort_values("step", kind="stable").reset_index(drop=True)

    accounts = raw[raw["recipient"].str.startswith("C")]  # merchants (M...) are never paid fraud
    snapshot = (
        accounts.assign(is_transfer=(accounts["type"] == "TRANSFER").astype("int32"))
        .groupby("recipient", observed=True)
        .agg(
            n_prior=("amount", "size"),
            amount_prior=("amount", "sum"),
            transfers_prior=("is_transfer", "sum"),
            last_step=("step", "max"),
        )
        .reset_index()
        .rename(columns={"recipient": "account"})
    )
    return transactions, snapshot


def make_synthetic(hours: int = LAST_STEP, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """PaySim-shaped fake data in the raw (renamed) layout, for tests and CI.

    Normal traffic follows a daily cycle and pays a pool of established accounts.
    Fraud (under 1% of transfers and cash-outs): a victim's whole balance goes to a
    usually brand-new mule account, at any hour, and is then cashed out. Noisy on
    purpose, so models are useful but not perfect."""
    rng = np.random.default_rng(seed)
    steps = np.arange(1, hours + 1)
    hour = (steps - 1) % 24
    volume = rng.poisson(20 + 280 * np.exp(-(((hour - 14) / 5) ** 2)))
    step = np.repeat(steps, volume)
    n = len(step)
    kinds = np.array(["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"])
    kind = kinds[rng.choice(5, size=n, p=[0.34, 0.35, 0.21, 0.08, 0.02])]
    amount = rng.lognormal(np.where(kind == "TRANSFER", 11.5, 10.5), 1.0)
    balance = amount * rng.uniform(1.05, 6, n)
    pool = np.array([f"C{100000 + i}" for i in range(4000)])
    popularity = 1 / np.arange(1, len(pool) + 1) ** 0.8
    recipient = pool[rng.choice(len(pool), size=n, p=popularity / popularity.sum())]
    first_timer = rng.random(n) < 0.06
    recipient = np.where(
        first_timer, np.char.add("C", rng.integers(5 * 10**5, 6 * 10**5, n).astype(str)), recipient
    )
    recipient = np.where(
        kind == "PAYMENT", np.char.add("M", rng.integers(1, 5000, n).astype(str)), recipient
    )
    normal = pd.DataFrame(
        {
            "step": step,
            "type": kind,
            "amount": amount,
            "sender": np.char.add("C", rng.integers(1, 10**8, n).astype(str)),
            "sender_balance_before": balance,
            "sender_balance_after": balance - amount,
            "recipient": recipient,
            "recipient_balance": rng.lognormal(11, 1.5, n),
            TARGET: 0,
        }
    )
    cases = rng.poisson(0.25, len(steps))
    f_step = np.repeat(steps, cases)
    m = len(f_step)
    f_amount = np.minimum(rng.lognormal(12.6, 1.1, m), 1e7)
    new_mule = rng.random(m) < 0.7
    mule = np.where(
        new_mule,
        np.char.add("C", (9 * 10**5 + np.arange(m)).astype(str)),
        pool[rng.integers(0, len(pool), m)],
    )
    victim = np.char.add("C", rng.integers(1, 10**8, m).astype(str))
    transfers = pd.DataFrame(
        {
            "step": f_step,
            "type": "TRANSFER",
            "amount": f_amount,
            "sender": victim,
            "sender_balance_before": f_amount,
            "sender_balance_after": 0.0,
            "recipient": mule,
            "recipient_balance": np.where(new_mule, 0.0, rng.lognormal(11, 1.5, m)),
            TARGET: 1,
        }
    )
    cash_outs = transfers.assign(
        type="CASH_OUT",
        sender=mule,
        recipient=np.char.add("C", rng.integers(1, 10**8, m).astype(str)),
        recipient_balance=rng.lognormal(10, 2, m),
    )
    raw = pd.concat([normal, transfers, cash_outs], ignore_index=True)
    raw = raw.sort_values("step", kind="stable").reset_index(drop=True)
    raw["recipient_balance_after"] = raw["recipient_balance"] + raw["amount"]
    raw["type"] = raw["type"].astype("category")
    raw["recipient"] = raw["recipient"].astype("string")
    raw["step"] = raw["step"].astype("int32")
    return raw


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_FILE)
    args = parser.parse_args()
    if not args.raw.exists():
        raise SystemExit(
            f"{args.raw} not found. Download PaySim from kaggle.com/datasets/ealaxi/paysim1 "
            "and unzip it into data/raw/."
        )
    raw = load_raw(args.raw)
    log.info("Loaded %d transactions up to hour %d", len(raw), LAST_STEP)
    transactions, snapshot = prepare(raw)
    TRANSACTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    transactions.to_csv(TRANSACTIONS_FILE, index=False)
    snapshot.to_csv(RECIPIENTS_FILE, index=False)
    log.info(
        "Wrote %d transfers and cash-outs (%d fraud) and %d recipient accounts",
        len(transactions),
        int(transactions[TARGET].sum()),
        len(snapshot),
    )


if __name__ == "__main__":
    main()
