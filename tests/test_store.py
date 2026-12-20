import numpy as np

from fraud_detection.data import prepare
from fraud_detection.store import RecipientStore, build_store


def test_store_lookup(recipients, tmp_path):
    build_store(recipients, tmp_path / "r.db")
    store = RecipientStore(tmp_path / "r.db")
    assert len(store) == len(recipients)
    row = recipients.iloc[0]
    found = store.lookup(row["account"])
    assert found["recipient_n_prior"] == row["n_prior"]
    assert found["recipient_last_step"] == row["last_step"]
    unknown = store.lookup("C-never-seen")
    assert unknown["recipient_n_prior"] == 0 and np.isnan(unknown["recipient_last_step"])


def test_serving_features_match_training(raw, transactions, tmp_path):
    """The store, built from everything before an hour, must give the API the same
    recipient history that training computed for transactions in that hour."""
    step = int(transactions["step"].iloc[len(transactions) // 2])
    _, snapshot = prepare(raw[raw["step"] < step])
    build_store(snapshot, tmp_path / "r.db")
    store = RecipientStore(tmp_path / "r.db")
    rows = transactions[transactions["step"] == step].head(25)
    assert len(rows)
    for _, row in rows.iterrows():
        served = store.lookup(row["recipient"])
        assert served["recipient_n_prior"] == row["recipient_n_prior"]
        assert np.isclose(served["recipient_amount_prior"], row["recipient_amount_prior"])
        assert served["recipient_transfers_prior"] == row["recipient_transfers_prior"]
        assert np.isclose(
            np.nan_to_num(served["recipient_last_step"], nan=-1),
            np.nan_to_num(row["recipient_last_step"], nan=-1),
        )


def test_store_opens_read_only(recipients, tmp_path):
    path = tmp_path / "r.db"
    build_store(recipients, path)
    path.chmod(0o444)
    tmp_path.chmod(0o555)  # like the container's read-only file system
    try:
        assert RecipientStore(path).lookup(recipients["account"].iloc[0])["recipient_n_prior"] > 0
    finally:
        tmp_path.chmod(0o755)
