import numpy as np
import pandas as pd

from fraud_detection.config import EXCLUDED_DAYS, SCORED_TYPES, TARGET
from fraud_detection.data import prepare, recipient_history
from fraud_detection.features import FEATURES, NEVER, build_features


def test_history_counts_only_earlier_hours():
    raw = pd.DataFrame(
        {
            "step": [1, 1, 2, 5],
            "type": ["TRANSFER", "CASH_OUT", "TRANSFER", "TRANSFER"],
            "amount": [100.0, 50.0, 10.0, 1.0],
            "recipient": ["C1", "C1", "C1", "C1"],
        }
    )
    h = recipient_history(raw).set_index("step")
    # Two payments in hour 1 do not see each other; hour 2 sees both, hour 5 all three.
    assert h.loc[1, "recipient_n_prior"] == 0
    assert h.loc[2, "recipient_n_prior"] == 2
    assert h.loc[2, "recipient_amount_prior"] == 150.0
    assert h.loc[2, "recipient_transfers_prior"] == 1
    assert h.loc[5, "recipient_n_prior"] == 3
    assert h.loc[5, "recipient_last_step"] == 2
    assert np.isnan(h.loc[1, "recipient_last_step"])


def test_prepare_keeps_scored_types_and_drops_bad_days(transactions):
    assert set(transactions["type"]) <= set(SCORED_TYPES)
    assert not set(transactions["day"]) & EXCLUDED_DAYS
    assert transactions[TARGET].between(0, 1).all()
    assert transactions["step"].is_monotonic_increasing


def test_snapshot_matches_full_history(raw, recipients):
    accounts = raw[raw["recipient"].str.startswith("C")]
    counts = accounts.groupby("recipient", observed=True).size()
    snap = recipients.set_index("account")["n_prior"]
    assert snap.sort_index().equals(counts.sort_index().rename("n_prior"))
    assert not recipients["account"].str.startswith("M").any()


def test_features_are_readable(transactions):
    f = build_features(transactions.head(500))
    assert list(f.columns) == FEATURES
    assert f["hour"].between(0, 23).all()
    new = transactions.head(500)["recipient_n_prior"] == 0
    assert (f.loc[new, "recipient_new"] == 1).all()
    assert (f.loc[new, "recipient_hours_since_last"] == NEVER).all()
    assert not f.isna().any().any()


def test_prepare_is_deterministic(raw):
    a, _ = prepare(raw)
    b, _ = prepare(raw)
    pd.testing.assert_frame_equal(a, b)
