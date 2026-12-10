"""Classification metrics used throughout the project (one definition for every model/fold)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_fscore_support, precision_score,
                             recall_score, roc_auc_score)


def compute_metrics(y_true, y_pred, probs, classes: list[str]) -> dict:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); probs = np.asarray(probs, dtype=np.float64)
    labels = list(range(len(classes)))
    out = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred, labels=labels),
        "qwk": cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"),
        "mae_class_index": float(np.abs(y_true - y_pred).mean()),
    }
    err = y_true != y_pred
    out["n_errors"] = int(err.sum())
    out["adjacent_error_share"] = float((np.abs(y_true - y_pred)[err] == 1).mean()) if err.any() else float("nan")
    present = np.unique(y_true)
    if len(present) == len(classes) == 2:   # binary task: AUC of the positive (second) class
        out["roc_auc_macro_ovr"] = out["roc_auc_weighted_ovr"] = roc_auc_score(y_true, probs[:, 1])
    elif len(present) == len(classes):
        out["roc_auc_macro_ovr"] = roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)
        out["roc_auc_weighted_ovr"] = roc_auc_score(y_true, probs, multi_class="ovr", average="weighted", labels=labels)
    else:
        out["roc_auc_macro_ovr"] = out["roc_auc_weighted_ovr"] = float("nan")
    pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    for i, c in enumerate(classes):
        out[f"precision__{c}"] = pr[i]; out[f"recall__{c}"] = rc[i]; out[f"f1__{c}"] = f1[i]
        out[f"support__{c}"] = int(sup[i])
        yb = (y_true == i).astype(int)
        out[f"auc__{c}"] = roc_auc_score(yb, probs[:, i]) if 0 < yb.sum() < len(yb) else float("nan")
        tn = ((y_true != i) & (y_pred != i)).sum(); fp = ((y_true != i) & (y_pred == i)).sum()
        out[f"specificity__{c}"] = tn / (tn + fp) if (tn + fp) else float("nan")
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in out.items()}
