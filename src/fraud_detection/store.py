"""Recipient feature store: what each account has received so far.

At scoring time the API looks up the receiving account here, so the model sees the
same recipient history it was trained on. In production this would be a low-latency
store (Redis, DynamoDB, a feature platform) updated by the payment stream; here it is
a read-only SQLite snapshot taken at the end of the simulated period, shipped with
the model.
"""

import sqlite3
import threading
from pathlib import Path

import numpy as np
import pandas as pd

STORE_FILE = "recipients.db"
COLUMNS = ["n_prior", "amount_prior", "transfers_prior", "last_step"]


def build_store(snapshot: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.unlink(missing_ok=True)
    with sqlite3.connect(path) as con:
        con.execute(
            "CREATE TABLE recipients (account TEXT PRIMARY KEY, n_prior INTEGER, "
            "amount_prior REAL, transfers_prior INTEGER, last_step INTEGER) WITHOUT ROWID"
        )
        con.executemany(
            "INSERT INTO recipients VALUES (?, ?, ?, ?, ?)",
            snapshot[["account", *COLUMNS]].itertuples(index=False, name=None),
        )
    con.close()


class RecipientStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._local = threading.local()

    def _con(self) -> sqlite3.Connection:
        # Read-only and immutable: works on the container's read-only file system.
        if not hasattr(self._local, "con"):
            uri = f"file:{self.path}?mode=ro&immutable=1"
            self._local.con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        return self._local.con

    def lookup(self, account: str) -> dict:
        """History of one account; a never-seen account has none."""
        row = (
            self._con()
            .execute(f"SELECT {', '.join(COLUMNS)} FROM recipients WHERE account = ?", (account,))
            .fetchone()
        )
        if row is None:
            return {
                "recipient_n_prior": 0,
                "recipient_amount_prior": 0.0,
                "recipient_transfers_prior": 0,
                "recipient_last_step": np.nan,
            }
        n, total, transfers, last = row
        return {
            "recipient_n_prior": n,
            "recipient_amount_prior": total,
            "recipient_transfers_prior": transfers,
            "recipient_last_step": float(last),
        }

    def __len__(self) -> int:
        return self._con().execute("SELECT COUNT(*) FROM recipients").fetchone()[0]
