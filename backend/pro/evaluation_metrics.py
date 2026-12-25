"""Metric accounting for multiclass predictions with an abstention outcome."""
from __future__ import print_function

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_score, recall_score)


def multiclass_metrics_with_abstention(y_true, y_pred, class_labels=(0, 1, 2),
                                       abstain_label=3, malicious_label=2):
    """Score final decisions, counting abstentions as errors for true classes.

    The confusion matrix has one row per true class and one prediction column
    per class plus a final abstention column. Macro and weighted F1 are over
    the declared true classes only; an abstention cannot become a fourth true
    class or a malicious prediction.
    """
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    labels = tuple(int(x) for x in class_labels)
    abstain = int(abstain_label)
    if true.ndim != 1 or pred.ndim != 1 or len(true) != len(pred) or not len(true):
        raise ValueError("y_true and y_pred must be non-empty, aligned one-dimensional arrays")
    if not labels or len(set(labels)) != len(labels) or abstain in labels:
        raise ValueError("class labels must be unique and distinct from the abstention label")
    if not set(np.unique(true)).issubset(set(labels)):
        raise ValueError("y_true contains a value outside the declared classes")
    allowed_predictions = set(labels) | {abstain}
    if not set(np.unique(pred)).issubset(allowed_predictions):
        raise ValueError("y_pred contains a value outside the classes and abstention label")

    matrix_labels = list(labels) + [abstain]
    class_position = {label: index for index, label in enumerate(labels)}
    prediction_position = {label: index for index, label in enumerate(matrix_labels)}
    matrix = np.zeros((len(labels), len(matrix_labels)), dtype=np.int64)
    for actual, predicted in zip(true, pred):
        matrix[class_position[int(actual)], prediction_position[int(predicted)]] += 1
    result = {
        "accuracy": float(accuracy_score(true, pred)),
        "precision_macro": float(precision_score(true, pred, labels=list(labels),
                                                 average="macro", zero_division=0)),
        "recall_macro": float(recall_score(true, pred, labels=list(labels),
                                            average="macro", zero_division=0)),
        "macro_f1": float(f1_score(true, pred, labels=list(labels),
                                    average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true, pred, labels=list(labels),
                                       average="weighted", zero_division=0)),
        "confusion_matrix_rows_true_cols_pred": matrix.tolist(),
        "confusion_matrix_prediction_order": matrix_labels,
        "unknown_count": int(np.sum(pred == abstain)),
        "unknown_as_error": True,
        "metric_policy": "Accuracy denominator includes every labeled row; abstentions are incorrect. Precision/Recall/F1 are over declared classes; Unknown is a prediction outcome, not a true class.",
    }
    if malicious_label in labels:
        result["malicious_f1"] = float(f1_score(true == malicious_label,
                                                pred == malicious_label,
                                                zero_division=0))
        result["malicious_recall"] = float(recall_score(true == malicious_label,
                                                        pred == malicious_label,
                                                        zero_division=0))
    return result
