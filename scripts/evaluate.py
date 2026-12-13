#!/usr/bin/env python3
"""Honest evaluation of the baseline.

Reports ONLY: macro-F1, per-class recall / precision / support, and the
confusion matrix. Overall accuracy is computed for internal reference but
is deliberately NOT a headline metric: with `none` dominating WM-811K it
would flatter the model. See README '指标诚信口径'.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    d = np.load(ROOT / "results" / "predictions.npz", allow_pickle=False)
    y_true, y_pred = d["y_true"], d["y_pred"]
    labels = [str(x) for x in d["label_names"]]
    labels = [lab for lab in labels if (y_true == lab).any() or (y_pred == lab).any()]

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    report = classification_report(y_true, y_pred, labels=labels,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "test_wafers": int(len(y_true)),
        "macro_f1": round(macro_f1, 4),
        "per_class": {
            lab: {
                "recall": round(float(report[lab]["recall"]), 4),
                "precision": round(float(report[lab]["precision"]), 4),
                "f1": round(float(report[lab]["f1-score"]), 4),
                "support": int(report[lab]["support"]),
            } for lab in labels
        },
        "note": "Lot-disjoint test split. Overall accuracy intentionally not "
                "reported as a headline metric (class imbalance).",
    }
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    np.savetxt(ROOT / "results" / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(labels))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="left")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"WaferLens baseline confusion matrix (macro-F1={macro_f1:.3f})")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "confusion_matrix.png", dpi=130)
    print("saved results/metrics.json, confusion_matrix.csv/png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
