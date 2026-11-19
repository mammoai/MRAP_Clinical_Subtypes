"""Evaluation metrics for mammogram classification."""

import logging
from typing import Dict, List, Optional, Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

CLASS_NAMES = ["Luminal", "HER2", "TN"]
NUM_CLASSES = 3


def class_names_for(num_classes: int):
    """Return the per-class display names for a given output-class count."""
    if int(num_classes) == len(CLASS_NAMES):
        return CLASS_NAMES
    return [f"Class {i}" for i in range(int(num_classes))]


logger = logging.getLogger(__name__)


def _per_class_mcc(y_true: np.ndarray, y_pred: np.ndarray, class_label: int) -> float:
    """One-vs-rest MCC for one class; NaN if the class is absent from y_true or never predicted."""
    yb_true = (y_true == class_label).astype(int)
    yb_pred = (y_pred == class_label).astype(int)

    if len(np.unique(yb_true)) < 2 or len(np.unique(yb_pred)) < 2:
        return float("nan")

    return float(matthews_corrcoef(yb_true, yb_pred))


def _per_class_auc(
    y_true: np.ndarray,
    P: np.ndarray,
    class_label: int,
    col_index: int,
) -> float:
    """One-vs-rest ROC-AUC for one class (scores P[:, col_index]); NaN if the class is absent."""
    yb = (y_true == class_label).astype(int)
    if yb.sum() == 0 or yb.sum() == len(yb):
        return float("nan")
    return float(roc_auc_score(yb, P[:, col_index]))


def _per_class_auprc(
    y_true: np.ndarray,
    P: np.ndarray,
    class_label: int,
    col_index: int,
) -> float:
    """One-vs-rest area under the precision-recall curve (np.trapz); NaN if the class is absent."""
    yb = (y_true == class_label).astype(int)
    if yb.sum() == 0:
        return float("nan")
    prec, rec, _ = precision_recall_curve(yb, P[:, col_index])
    # recall ascending for np.trapz
    return float(np.trapz(prec[::-1], rec[::-1]))


def calculate_metrics(
    y_true,
    y_pred,
    probabilities=None,
    class_names: Optional[List[str]] = None,
    split: Optional[str] = None,
    average_f1: str = "weighted",
    multi_class_auc: str = "ovr",
    num_classes: int = NUM_CLASSES,
) -> Dict[str, Any]:
    """Aggregate and per-class (one-vs-rest) metrics from labels, predictions and (N, C) probabilities.

    Keys: accuracy, f1_score, mcc, balanced_accuracy, auc_score (macro), auc_weighted,
    ap_/auprc_ macro and weighted, per_class[name] = {mcc, auc, auprc, ap, n_samples}
    and the flat mcc_/auc_/auprc_/ap_<name>.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    P = None if probabilities is None else np.asarray(probabilities)

    # the probability columns give the number of classes
    if P is not None and P.ndim == 2:
        num_classes = P.shape[1]

    unique_classes = np.unique(y_true)
    n_present = len(unique_classes)

    if n_present < num_classes:
        print(
            f"⚠️  [{split or 'split'}] Only {n_present}/{num_classes} classes present "
            f"({unique_classes.tolist()}). "
            f"Metrics computed on present classes only."
        )

    if class_names is None:
        active_names = class_names_for(num_classes)
        class_names = [
            active_names[c] if c < len(active_names) else f"Class {c}"
            for c in unique_classes
        ]

    accuracy = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average=average_f1,
                  labels=unique_classes, zero_division=0)

    # probability-based metrics stay NaN until computed
    metrics: Dict[str, Any] = {
        "accuracy":          accuracy,
        "f1_score":          f1,
        "mcc":               mcc,
        "balanced_accuracy": balanced_acc,
        "split":             split,
        "class_names":       class_names,
        "n_classes":         n_present,
        "unique_classes":    unique_classes.tolist(),
        "auc_score":         float("nan"),
        "auc_weighted":      float("nan"),
        "ap_macro":          float("nan"),
        "ap_weighted":       float("nan"),
        "auprc_macro":       float("nan"),
        "auprc_weighted":    float("nan"),
        "per_class":         {},
    }

    # per-class MCC (no probabilities needed)
    for c, cname in zip(unique_classes, class_names):
        pc_mcc = _per_class_mcc(y_true, y_pred, c)
        metrics["per_class"].setdefault(cname, {}).update({
            "mcc":       pc_mcc,
            "n_samples": int(np.sum(y_true == c)),
            "auc":       float("nan"),
            "auprc":     float("nan"),
            "ap":        float("nan"),
        })
        metrics[f"mcc_{cname}"] = pc_mcc

    for cname in class_names:
        for prefix in ("auc", "auprc", "ap"):
            metrics[f"{prefix}_{cname}"] = float("nan")

    # per-class AUC / AUPRC / AP and aggregates
    if P is not None:
        try:
            if P.ndim != 2:
                raise ValueError(f"probabilities must be 2D; got {P.shape}")
            if P.shape[1] < num_classes:
                raise ValueError(
                    f"probabilities has {P.shape[1]} columns but model has {num_classes} classes"
                )

            if n_present < 2:
                pass   # AUC undefined with only one class present

            else:
                valid_aps, valid_auprc, valid_counts = [], [], []

                for col_idx, c in enumerate(unique_classes):
                    cname = class_names[col_idx]
                    n_pos = int(np.sum(y_true == c))

                    pc_auc   = _per_class_auc(y_true, P, c, c)
                    pc_auprc = _per_class_auprc(y_true, P, c, c)
                    pc_ap = (
                        float(average_precision_score(
                            (y_true == c).astype(int), P[:, c]
                        ))
                        if n_pos > 0 else float("nan")
                    )

                    metrics["per_class"][cname]["auc"]   = pc_auc
                    metrics["per_class"][cname]["auprc"] = pc_auprc
                    metrics["per_class"][cname]["ap"]    = pc_ap

                    metrics[f"auc_{cname}"]   = pc_auc
                    metrics[f"auprc_{cname}"] = pc_auprc
                    metrics[f"ap_{cname}"]    = pc_ap

                    if not np.isnan(pc_ap):
                        valid_aps.append(pc_ap)
                        valid_auprc.append(pc_auprc)
                        valid_counts.append(n_pos)

                P_present = P[:, unique_classes]
                try:
                    if n_present == 2:
                        # sklearn reads two columns as a binary problem: average the
                        # per-class one-vs-rest AUCs instead (same definition as OvR macro)
                        aucs = [metrics[f"auc_{class_names[i]}"] for i in range(n_present)]
                        counts = [int(np.sum(y_true == c)) for c in unique_classes]
                        metrics["auc_score"] = float(np.mean(aucs))
                        metrics["auc_weighted"] = float(np.average(aucs, weights=counts))
                    else:
                        metrics["auc_score"] = float(
                            roc_auc_score(
                                y_true, P_present,
                                labels=unique_classes,
                                multi_class=multi_class_auc,
                                average="macro",
                            )
                        )
                        metrics["auc_weighted"] = float(
                            roc_auc_score(
                                y_true, P_present,
                                labels=unique_classes,
                                multi_class=multi_class_auc,
                                average="weighted",
                            )
                        )
                except Exception as e:
                    print(f"  [warn] AUC computation failed: {e}")

                if valid_aps:
                    total_present = max(sum(valid_counts), 1)
                    w = np.array(valid_counts) / total_present

                    metrics["ap_macro"]       = float(np.mean(valid_aps))
                    metrics["ap_weighted"]    = float(np.average(valid_aps,    weights=w))
                    metrics["auprc_macro"]    = float(np.mean(valid_auprc))
                    metrics["auprc_weighted"] = float(np.average(valid_auprc,  weights=w))

        except Exception as e:
            import traceback
            print(f"Error calculating per-class metrics: {e}")
            traceback.print_exc()

    return metrics
