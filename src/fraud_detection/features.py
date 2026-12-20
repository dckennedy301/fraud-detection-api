"""Model features, from one transaction plus the recipient's history before it.

Everything here must be computable at the moment a transaction arrives: the
transaction itself, and what the system already knows about the receiving account
(its earlier incoming transactions and its balance). Recipient history matters
because mule accounts receive money from many victims, usually soon after opening.
"""

import numpy as np
import pandas as pd

# Columns a scored transaction must provide (the API builds them from the request
# and the recipient feature store; training builds them from the history).
TRANSACTION_COLUMNS = [
    "type",
    "amount",
    "step",
    "recipient_balance",
    "recipient_n_prior",
    "recipient_amount_prior",
    "recipient_transfers_prior",
    "recipient_last_step",  # NaN when the recipient has never received money
]

# Champion v1: only what is in the transaction itself.
BASIC_FEATURES = ["is_transfer", "log_amount", "hour"]
RECIPIENT_FEATURES = [
    "recipient_new",
    "recipient_n_prior",
    "recipient_log_amount_prior",
    "recipient_transfers_prior",
    "recipient_hours_since_last",
    "recipient_log_balance",
]
FEATURES = BASIC_FEATURES + RECIPIENT_FEATURES

FEATURE_DESCRIPTIONS = {
    "is_transfer": "Transaction type",
    "log_amount": "Transaction amount",
    "hour": "Hour of the day",
    "recipient_new": "Recipient has never received money before",
    "recipient_n_prior": "Payments the recipient has received before",
    "recipient_log_amount_prior": "Total the recipient has received before",
    "recipient_transfers_prior": "Transfers the recipient has received before",
    "recipient_hours_since_last": "Hours since the recipient last received money",
    "recipient_log_balance": "Recipient's balance before this payment",
}

# For a recipient that has never received money, "hours since last" is set to this.
NEVER = 1000.0


def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    since = (tx["step"] - tx["recipient_last_step"]).clip(lower=0)
    return pd.DataFrame(
        {
            "is_transfer": (tx["type"] == "TRANSFER").astype(float),
            "log_amount": np.log1p(tx["amount"].clip(lower=0)),
            "hour": ((tx["step"] - 1) % 24).astype(float),
            "recipient_new": (tx["recipient_n_prior"] == 0).astype(float),
            "recipient_n_prior": tx["recipient_n_prior"].astype(float),
            "recipient_log_amount_prior": np.log1p(tx["recipient_amount_prior"].clip(lower=0)),
            "recipient_transfers_prior": tx["recipient_transfers_prior"].astype(float),
            "recipient_hours_since_last": since.fillna(NEVER).clip(upper=NEVER).astype(float),
            "recipient_log_balance": np.log1p(tx["recipient_balance"].clip(lower=0)),
        },
        index=tx.index,
    )[FEATURES]
