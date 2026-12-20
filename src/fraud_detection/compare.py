"""Champion vs challenger review: promote a new model only if it holds up.

Compares the live model (models/) with a challenger (models/challenger/) on the same
unseen test days and writes the review to review.json. The challenger is promoted
only if every check passes:

    - ranking power:  precision-recall AUC no more than 0.01 below the champion
    - fraud caught:   share of fraud cases alerted no more than 2 points lower
    - value caught:   share of stolen value alerted no more than 2 points lower
    - alert volume:   alerts stay within 120% of the fraud team's budget
    - block accuracy: at least 85% of blocked transactions are fraud
    - speed:          95% of single-transaction scores (with reasons) in under 25 ms

Usage:
    python -m fraud_detection.compare             # write the review, print the verdict
    python -m fraud_detection.compare --promote   # also make the challenger live, if passed
"""

import argparse
import json
import logging
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.config import ALERT_RATE, HOLDOUT_FILE, MODEL_DIR
from fraud_detection.model import META_FILE, MODEL_FILE, FraudModel
from fraud_detection.monitoring import REFERENCE_FILE

log = logging.getLogger(__name__)
REVIEW_FILE = "review.json"
MODEL_FILES = [MODEL_FILE, META_FILE, "report.json", REFERENCE_FILE]

MAX_PR_AUC_DROP = 0.01
MAX_RECALL_DROP = 0.02
MAX_ALERT_LOAD = 1.2
MIN_BLOCK_PRECISION = 0.85
MAX_P95_MS = 25.0


def latency_p95_ms(model: FraudModel, holdout: pd.DataFrame, n: int = 300) -> float:
    """Time single-transaction scoring as the API does it: score, decision, reasons."""
    sample = holdout.sample(n, random_state=0, replace=len(holdout) < n)
    times = []
    for i in range(len(sample)):
        row = sample.iloc[[i]]
        start = time.perf_counter()
        scores, _ = model.explain(row)
        model.decision(float(scores[0]))
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times[10:], 95))  # skip warm-up calls


def summarise(model: FraudModel, holdout: pd.DataFrame) -> dict:
    m = model.metadata.metrics
    return {
        "version": model.metadata.version,
        "trained_on": model.metadata.trained_on,
        "features": len(model.metadata.feature_names),
        "pr_auc": m["pr_auc"],
        "roc_auc": m["roc_auc"],
        "recall": m["recall"],
        "value_caught": m["value_caught"],
        "precision": m["precision"],
        "alert_rate": m["alert_rate"],
        "alerts_per_day": m["alerts_per_day"],
        "false_alerts_per_1000": m["false_alerts_per_1000"],
        "block_precision": m["block_precision"],
        "block_recall": m["block_recall"],
        "latency_p95_ms": round(latency_p95_ms(model, holdout), 2),
    }


def review(champion_dir: Path, challenger_dir: Path) -> dict:
    champion = FraudModel.load(champion_dir)
    challenger = FraudModel.load(challenger_dir)
    holdout = pd.read_csv(champion_dir / HOLDOUT_FILE)
    a, b = summarise(champion, holdout), summarise(challenger, holdout)
    checks = [
        _check(
            "Ranking power (precision-recall AUC)",
            b["pr_auc"] >= a["pr_auc"] - MAX_PR_AUC_DROP,
            f"{b['pr_auc']:.3f} vs {a['pr_auc']:.3f} (allowed drop {MAX_PR_AUC_DROP})",
        ),
        _check(
            "Fraud cases caught",
            b["recall"] >= a["recall"] - MAX_RECALL_DROP,
            f"{b['recall']:.1%} vs {a['recall']:.1%}",
        ),
        _check(
            "Stolen value caught",
            b["value_caught"] >= a["value_caught"] - MAX_RECALL_DROP,
            f"{b['value_caught']:.1%} vs {a['value_caught']:.1%}",
        ),
        _check(
            "Alerts within the team's budget",
            b["alert_rate"] <= ALERT_RATE * MAX_ALERT_LOAD,
            f"{b['alert_rate']:.2%} of transactions, about {b['alerts_per_day']:,.0f} a day "
            f"(budget {ALERT_RATE:.1%}, limit {ALERT_RATE * MAX_ALERT_LOAD:.1%})",
        ),
        _check(
            "Blocked transactions are fraud",
            b["block_precision"] >= MIN_BLOCK_PRECISION or b["block_recall"] == 0,
            f"{b['block_precision']:.1%} (minimum {MIN_BLOCK_PRECISION:.0%})",
        ),
        _check(
            "Scoring speed (95th percentile)",
            b["latency_p95_ms"] <= MAX_P95_MS,
            f"{b['latency_p95_ms']:.1f} ms (limit {MAX_P95_MS:.0f} ms)",
        ),
    ]
    passed = all(c["passed"] for c in checks)
    return {
        "reviewed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "champion": a,
        "challenger": b,
        "checks": checks,
        "passed": passed,
        "decision": "promote" if passed else "keep champion",
        "promoted": False,
    }


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def promote(champion_dir: Path, challenger_dir: Path, result: dict) -> Path:
    """Archive the champion, copy the challenger in, keep the review with the new model.
    The holdout and the recipient store are data, not model: they stay in place."""
    old = json.loads((champion_dir / META_FILE).read_text())["version"]
    archive = champion_dir / "archive" / old
    archive.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        if (champion_dir / name).exists():
            shutil.copy2(champion_dir / name, archive / name)
    for name in MODEL_FILES:
        shutil.copy2(challenger_dir / name, champion_dir / name)
    result["promoted"] = True
    (champion_dir / REVIEW_FILE).write_text(json.dumps(result, indent=2))
    return archive


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    champion_dir, challenger_dir = args.model_dir, args.model_dir / "challenger"

    result = review(champion_dir, challenger_dir)
    for directory in (challenger_dir, champion_dir):
        (directory / REVIEW_FILE).write_text(json.dumps(result, indent=2))
    for c in result["checks"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['name']}: {c['detail']}")
    print(f"Decision: {result['decision']}")

    if args.promote:
        if not result["passed"]:
            raise SystemExit("Not promoted: the challenger failed at least one check.")
        archive = promote(champion_dir, challenger_dir, result)
        print(f"Promoted {result['challenger']['version']}; old model archived in {archive}")


if __name__ == "__main__":
    main()
