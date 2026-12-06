"""One evaluation function for every classifier (PLAN.md Day 4).

Macro F1 averages over the labels that occur in y_true, so a test set with only
two labels is not dragged down by labels it cannot measure. Per-label rows are
still reported for all five labels, with support 0 where a label is absent.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from inboxsignal.labels import DISPLAY_NAMES, LABELS


def evaluate(y_true: list[str], y_pred: list[str]) -> dict:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    unknown = (set(y_true) | set(y_pred)) - set(LABELS)
    if unknown:
        raise ValueError(f"unknown labels: {sorted(unknown)}")
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(LABELS), zero_division=0
    )
    per_label = {
        label: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }
        for i, label in enumerate(LABELS)
    }
    present = [lbl for lbl in LABELS if per_label[lbl]["support"] > 0]
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": sum(per_label[lbl]["f1"] for lbl in present) / len(present),
        "labels_in_macro": present,
        "per_label": per_label,
        "confusion": confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist(),
    }


def plot_confusion(result: dict, path: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    names = [DISPLAY_NAMES[lbl] for lbl in LABELS]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(
        result["confusion"], annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=names, yticklabels=names, ax=ax, linewidths=0.5, linecolor="white",
    )  # fmt: skip
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def per_label_table(result: dict) -> str:
    lines = ["| Label | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for label in LABELS:
        m = result["per_label"][label]
        lines.append(
            f"| {DISPLAY_NAMES[label]} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} | {m['support']} |"
        )
    return "\n".join(lines)
