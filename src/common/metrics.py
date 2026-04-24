from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List

import numpy as np


def compute_classification_metrics(
    y_true: Iterable[int], y_pred: Iterable[int], num_classes: int
) -> Dict[str, object]:
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[int(true_label), int(pred_label)] += 1
    per_class = cm.diagonal() / np.clip(cm.sum(axis=1), 1, None)
    return {
        "accuracy": float((y_true == y_pred).mean() if len(y_true) else 0.0),
        "macro_f1": float(_macro_f1_from_confusion_matrix(cm)),
        "per_class_accuracy": per_class.tolist(),
        "confusion_matrix": cm.tolist(),
    }


def _macro_f1_from_confusion_matrix(cm: np.ndarray) -> float:
    f1_scores = []
    for class_id in range(cm.shape[0]):
        tp = float(cm[class_id, class_id])
        fp = float(cm[:, class_id].sum() - tp)
        fn = float(cm[class_id, :].sum() - tp)
        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2 * precision * recall / (precision + recall))
    return float(np.mean(f1_scores))


def softmax_entropy(probs: np.ndarray) -> np.ndarray:
    return -(probs * np.log(np.clip(probs, 1e-8, 1.0))).sum(axis=1)


def class_distribution(values: Iterable[int], num_classes: int) -> List[int]:
    counts = Counter(values)
    return [int(counts.get(i, 0)) for i in range(num_classes)]


def kl_to_uniform(counts: Iterable[int]) -> float:
    counts = np.asarray(list(counts), dtype=np.float64)
    if counts.sum() == 0:
        return 0.0
    p = counts / counts.sum()
    q = np.full_like(p, 1.0 / len(p))
    return float(np.sum(p * np.log(np.clip(p / q, 1e-8, None))))
