from __future__ import annotations

import numpy as np

try:
    from .dataset import ATTR_COLS, IGNORE_INDEX
except ImportError:
    from dataset import ATTR_COLS, IGNORE_INDEX


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    mask = y_true != ignore_index
    yt = y_true[mask].astype(np.int64)
    yp = y_pred[mask].astype(np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    if yt.size > 0:
        valid = (yt >= 0) & (yt < num_classes) & (yp >= 0) & (yp < num_classes)
        np.add.at(cm, (yt[valid], yp[valid]), 1)
    return cm


def compute_attribute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    ignore_index: int = IGNORE_INDEX,
) -> dict:
    num_classes = len(class_names)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes, ignore_index=ignore_index)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.int64)

    denom = 2.0 * tp + fp + fn
    f1_per_class = np.where(denom > 0, (2.0 * tp) / denom, 0.0)

    total = int(cm.sum())
    accuracy = float(tp.sum() / total) if total > 0 else 0.0
    macro_f1 = float(f1_per_class.mean()) if num_classes > 0 else 0.0
    weighted_f1 = (
        float(np.sum(f1_per_class * support) / support.sum()) if support.sum() > 0 else 0.0
    )

    per_class = {
        name: {
            "f1": round(float(f1_per_class[i]), 6),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }

    return {
        "n_eval": total,
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_multitask_metrics(
    targets: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],
    label_maps: dict[str, list[str]],
    ignore_index: int = IGNORE_INDEX,
) -> dict:
    per_attr: dict[str, dict] = {}
    for attr in ATTR_COLS:
        per_attr[attr] = compute_attribute_metrics(
            targets[attr], preds[attr], label_maps[attr], ignore_index=ignore_index
        )

    mean_macro_f1 = float(np.mean([per_attr[a]["macro_f1"] for a in ATTR_COLS]))
    mean_weighted_f1 = float(np.mean([per_attr[a]["weighted_f1"] for a in ATTR_COLS]))
    mean_accuracy = float(np.mean([per_attr[a]["accuracy"] for a in ATTR_COLS]))

    return {
        "mean_macro_f1": round(mean_macro_f1, 6),
        "mean_weighted_f1": round(mean_weighted_f1, 6),
        "mean_accuracy": round(mean_accuracy, 6),
        "per_attribute": per_attr,
    }


def top_confused_pairs(
    confusion_matrix: list[list[int]] | np.ndarray,
    class_names: list[str],
    top_k: int = 5,
) -> list[dict]:
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true_label": class_names[i],
                        "pred_label": class_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]


def format_metrics_table(metrics: dict) -> str:
    lines = [
        f"Mean Macro F1    : {metrics['mean_macro_f1']:.4f}",
        f"Mean Weighted F1 : {metrics['mean_weighted_f1']:.4f}",
        f"Mean Accuracy    : {metrics['mean_accuracy']:.4f}",
    ]
    for attr in ATTR_COLS:
        m = metrics["per_attribute"][attr]
        lines.append(
            f"  {attr:<8} | macro_f1={m['macro_f1']:.4f} | "
            f"weighted_f1={m['weighted_f1']:.4f} | acc={m['accuracy']:.4f} (n={m['n_eval']})"
        )
    return "\n".join(lines)