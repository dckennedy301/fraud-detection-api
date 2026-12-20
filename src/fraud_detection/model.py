"""The fraud model: score, allow / review / block decision and reason codes."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from fraud_detection.features import FEATURE_DESCRIPTIONS, NEVER, build_features

MODEL_FILE = "model.json"
META_FILE = "metadata.json"
MIN_REASON_IMPACT = 0.05  # ignore negligible contributions (log-odds)

# Reasons show readable values: the amount, not the log of the amount.
DISPLAY_VALUE = {
    "log_amount": "amount",
    "recipient_log_amount_prior": "recipient_amount_prior",
    "recipient_log_balance": "recipient_balance",
}


def readable(feature: str, value: float) -> str:
    """How a reason's value is shown to a person."""
    if feature == "is_transfer":
        return "Transfer" if value else "Cash-out"
    if feature == "recipient_new":
        return "Yes" if value else "No"
    if feature == "hour":
        return f"{int(value):02d}:00"
    if feature == "recipient_hours_since_last":
        return "Never received money" if value >= NEVER else f"{value:.0f} h"
    if feature in DISPLAY_VALUE:
        if value >= 1e6:
            return f"{value / 1e6:.2f}M"
        return f"{value / 1e3:.1f}k" if value >= 1e3 else f"{value:.0f}"
    return f"{value:g}"


@dataclass
class ModelMetadata:
    version: str
    feature_names: list[str]
    review_threshold: float  # score at or above which a transaction goes to the fraud team
    block_threshold: float  # score at or above which it is blocked (1.0: never)
    trained_on: str
    metrics: dict = field(default_factory=dict)


class FraudModel:
    """Wraps a native XGBoost Booster, so inference needs no scikit-learn."""

    def __init__(self, booster: xgb.Booster, metadata: ModelMetadata):
        self.booster = booster
        self.metadata = metadata

    def _inputs(self, tx: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        features = build_features(tx)
        return features, features[self.metadata.feature_names].to_numpy(np.float32)

    def score(self, tx: pd.DataFrame) -> np.ndarray:
        """Fraud scores (probability-like, 0-1) for a batch of transactions."""
        return self.booster.inplace_predict(self._inputs(tx)[1])

    def decision(self, score: float) -> str:
        if score >= self.metadata.block_threshold:
            return "block"
        if score >= self.metadata.review_threshold:
            return "review"
        return "allow"

    def decisions(self, scores: np.ndarray) -> np.ndarray:
        out = np.full(len(scores), "allow", dtype=object)
        out[scores >= self.metadata.review_threshold] = "review"
        out[scores >= self.metadata.block_threshold] = "block"
        return out

    def explain(self, tx: pd.DataFrame, top_n: int = 3) -> tuple[np.ndarray, list[list[dict]]]:
        """Scores and reasons in one pass. TreeSHAP contributions (built into XGBoost)
        add up to the model's log-odds, so the score comes from the same call.
        Reasons are the features that pushed each score up the most."""
        names = self.metadata.feature_names
        features, x = self._inputs(tx)
        matrix = xgb.DMatrix(x, feature_names=names)
        contribs = self.booster.predict(matrix, pred_contribs=True)
        scores = 1 / (1 + np.exp(-contribs.sum(axis=1)))
        shown = np.column_stack(
            [
                tx[DISPLAY_VALUE[n]].to_numpy(float) if n in DISPLAY_VALUE else features[n]
                for n in names
            ]
        )
        reasons = []
        for row, values in zip(contribs[:, :-1], shown, strict=True):
            reasons.append(
                [
                    {
                        "feature": names[j],
                        "description": FEATURE_DESCRIPTIONS[names[j]],
                        "value": round(float(values[j]), 2),
                        "display": readable(names[j], float(values[j])),
                        "impact": round(float(row[j]), 3),
                    }
                    for j in np.argsort(-row)[:top_n]
                    if row[j] >= MIN_REASON_IMPACT
                ]
            )
        return scores, reasons

    def reasons(self, tx: pd.DataFrame, top_n: int = 3) -> list[list[dict]]:
        return self.explain(tx, top_n)[1]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(directory / MODEL_FILE)
        (directory / META_FILE).write_text(json.dumps(asdict(self.metadata), indent=2))

    @classmethod
    def load(cls, directory: Path) -> "FraudModel":
        meta = ModelMetadata(**json.loads((Path(directory) / META_FILE).read_text()))
        booster = xgb.Booster()
        booster.load_model(Path(directory) / MODEL_FILE)
        return cls(booster, meta)
