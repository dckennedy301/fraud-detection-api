"""Static chart images for the README, drawn from models/report.json.

The demo page draws the same charts interactively from the same file.

Usage:
    python -m fraud_detection.charts            # writes docs/img/*.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from fraud_detection.config import MODEL_DIR  # noqa: E402

# Same palette as the credit-risk project (validated, light mode): model = indigo,
# comparison = orange, reference lines = grey. Text stays in text inks.
MODEL = "#4f46e5"
COMPARE = "#e8590c"
CONTEXT = "#9ca3af"
TEXT = "#111827"
MUTED = "#6b7280"
GRID = "#e5e7eb"

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "img"
NAMES = {
    "xgboost": ("XGBoost", MODEL, "-"),
    "logistic_regression": ("Logistic regression", COMPARE, "-"),
    "largest_amount": ("Largest amounts first", CONTEXT, "--"),
}


def _style(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=TEXT, pad=26)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _dot(ax, x, y, color=MODEL) -> None:
    ax.scatter([x], [y], s=40, color=color, edgecolor="white", linewidth=2, zorder=3)


def budget(r: dict, ax) -> None:
    b = r["budget"]
    rates = b["rates"]
    for key, (name, color, ls) in NAMES.items():
        ax.plot(rates, b[key]["recall"], color=color, lw=2, ls=ls, label=name)
    i = rates.index(b["chosen"])
    y = b["xgboost"]["recall"][i]
    ax.axvline(b["chosen"], color=CONTEXT, lw=1.2, ls=":")
    _dot(ax, b["chosen"], y)
    ax.annotate(
        f"Flag {b['chosen']:.1%} of payments:\nXGBoost catches {y:.0%} of fraud",
        (b["chosen"], y),
        xytext=(8, -30),
        textcoords="offset points",
        fontsize=9,
        color=TEXT,
    )
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=TEXT)
    ax.set_xlabel("Share of payments sent to the fraud team")
    ax.set_ylabel("Fraud cases caught")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, 1)
    _style(
        ax,
        "Fraud caught for a given review workload",
        f"{r['summary']['n_test']:,} test payments, {r['summary']['n_test_fraud']} of them fraud",
    )


def precision_recall(r: dict, ax) -> None:
    ax.axhline(r["summary"]["fraud_rate"], color=GRID, lw=1.2)
    for key, (name, color, ls) in NAMES.items():
        pts = r["pr"][key]["points"]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=color,
            lw=2,
            ls=ls,
            label=f"{name}  PR-AUC {r['pr'][key]['pr_auc']:.2f}",
        )
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=TEXT)
    ax.set_xlabel("Fraud cases caught (recall)")
    ax.set_ylabel("Alerts that are fraud (precision)")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _style(
        ax,
        "Better than the baselines",
        "Precision-recall on unseen test days; fraud is 0.16% of payments",
    )


def by_hour(r: dict, ax) -> None:
    rows = r["by_hour"]
    hours = [h["hour"] for h in rows]
    fraud_total = sum(h["fraud"] for h in rows)
    normal_total = sum(h["n"] - h["fraud"] for h in rows)
    normal = [(h["n"] - h["fraud"]) / normal_total for h in rows]
    fraud = [h["fraud"] / fraud_total for h in rows]
    ax.plot(hours, normal, color=COMPARE, lw=2)
    ax.plot(hours, fraud, color=MODEL, lw=2)
    ax.annotate(
        "Normal payments",
        (18, normal[18]),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=9,
        color=TEXT,
        va="center",
    )
    ax.annotate(
        "Fraud",
        (3, fraud[3]),
        xytext=(0, 8),
        textcoords="offset points",
        fontsize=9,
        color=TEXT,
        ha="center",
    )
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlim(0, 23)
    ax.set_ylim(0, None)
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("Share of the day's total")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _style(
        ax,
        "Fraud never sleeps",
        "Normal customers do: in PaySim nearly every night-time transfer is fraud",
    )


def training_curve(r: dict, ax) -> None:
    t = r["training"]
    best = t["best_round"]
    ax.plot(t["rounds"], t["train_pr_auc"], color=COMPARE, lw=2)
    ax.plot(t["rounds"], t["valid_pr_auc"], color=MODEL, lw=2)
    ax.axvline(best, color=CONTEXT, lw=1.2, ls="--")
    v = t["valid_pr_auc"][best - 1]
    _dot(ax, best, v)
    last = t["rounds"][-1]
    ax.annotate(
        "  Training days", (last, t["train_pr_auc"][-1]), va="center", fontsize=9, color=TEXT
    )
    ax.annotate(
        "  Validation days", (last, t["valid_pr_auc"][-1]), va="center", fontsize=9, color=TEXT
    )
    ax.annotate(
        f"Kept: {best} trees, PR-AUC {v:.2f}  ",
        (best, v),
        ha="right",
        va="bottom",
        fontsize=9,
        color=TEXT,
    )
    ax.set_xlim(0, last * 1.3)
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("PR-AUC")
    _style(ax, "How the model learned", "Training stops when validation PR-AUC stops improving")


CHARTS = {
    "budget": budget,
    "precision-recall": precision_recall,
    "by-hour": by_hour,
    "training-curve": training_curve,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path(MODEL_DIR) / "report.json")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    for name, draw in CHARTS.items():
        fig, ax = plt.subplots(figsize=(7, 4.4), dpi=150)
        draw(report, ax)
        fig.tight_layout()
        fig.savefig(args.out / f"{name}.png", facecolor="white")
        plt.close(fig)
        print(f"Wrote {args.out / f'{name}.png'}")


if __name__ == "__main__":
    main()
