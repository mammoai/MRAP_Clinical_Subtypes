"""Visualization utilities for mammogram classification."""

import os
import random
import traceback
from typing import List, Optional

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import umap
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

CLASS_NAMES = ["Luminal", "HER2", "TN"]


def get_marker_size(prob: float, min_size: float = 10, max_size: float = 50) -> float:
    """Calculate marker size based on probability."""
    prob = max(0, min(1, prob))
    return min_size + (max_size - min_size) * prob


def plot_umap_with_class_and_probabilities(
    embeddings: List[np.ndarray],
    labels: List[int],
    probabilities: np.ndarray,
    predictions: List[int],
    targets: List[int],
    mcc: float,
    auc: float,
    split: Optional[str] = None,
    epoch: Optional[int] = None,
    max_samples: int = 5000,
    seed: int = 0,
    save_path: str = None
) -> None:
    try:
        embeddings = np.asarray(embeddings)
        labels = np.asarray(labels)
        probabilities = np.asarray(probabilities)
        predictions = np.asarray(predictions)
        targets = np.asarray(targets)

        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be (N, D); got {embeddings.shape}")
        if not (len(embeddings) == len(labels) == len(probabilities) == len(predictions) == len(targets)):
            raise ValueError("Length mismatch among inputs.")
        if probabilities.ndim != 2 or probabilities.shape[1] < 2:
            raise ValueError(f"probabilities should be (N, C>=2); got {probabilities.shape}")

        n = len(embeddings)
        if n > max_samples:
            print(f"Sampling {max_samples} points for UMAP visualization")
            idx = np.random.default_rng(seed).choice(n, max_samples, replace=False)
            embeddings = embeddings[idx]
            labels = labels[idx]
            probabilities = probabilities[idx]
            predictions = predictions[idx]
            targets = targets[idx]

        reducer = umap.UMAP(n_components=2, random_state=seed)
        embeddings_2d = reducer.fit_transform(embeddings)

        unique_labels = np.unique(labels)
        n_classes = len(unique_labels)
        print(f"Detected {n_classes} classes: {unique_labels}")

        correct_predictions = (predictions == targets)

        # marker size = probability of the predicted class
        pred_safe = np.clip(predictions, 0, probabilities.shape[1] - 1)
        conf = probabilities[np.arange(len(probabilities)), pred_safe]
        marker_sizes = np.array([get_marker_size(p) for p in conf])

        distinct_colors = ['#de69a1', '#21965e', '#5ef16c']

        cmap = mcolors.ListedColormap(distinct_colors)

        boundaries = [-0.5] + [i + 0.5 for i in range(len(CLASS_NAMES))]
        norm = mcolors.BoundaryNorm(boundaries=boundaries, ncolors=cmap.N)

        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(14, 12))

        # correct predictions as o, incorrect as x
        idx_ok = np.where(correct_predictions)[0]
        idx_bad = np.where(~correct_predictions)[0]

        if len(idx_ok) > 0:
            ax.scatter(
                embeddings_2d[idx_ok, 0], embeddings_2d[idx_ok, 1],
                c=labels[idx_ok], cmap=cmap, norm=norm,
                s=marker_sizes[idx_ok], marker='o', alpha=0.85, linewidths=0
            )

        if len(idx_bad) > 0:
            ax.scatter(
                embeddings_2d[idx_bad, 0], embeddings_2d[idx_bad, 1],
                c=labels[idx_bad], cmap=cmap, norm=norm,
                s=marker_sizes[idx_bad], marker='x', alpha=0.95, linewidths=0.9
            )

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, ticks=list(unique_labels))

        class_names = [CLASS_NAMES[int(c)] for c in unique_labels]

        cbar.set_ticklabels(class_names)

        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=15, label='High Confidence'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10, label='Medium Confidence'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=5,  label='Low Confidence'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10, label='Correct Prediction'),
            plt.Line2D([0], [0], marker='x', color='w', markerfacecolor='gray', markersize=10, label='Incorrect Prediction'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.17, 0.1),
                  borderaxespad=0., title='Marker Legend')

        title = f'{split}_UMAP Embeddings\n{split}_MCC: {mcc:.4f}, {split}_AUC: {auc:.4f}'
        if epoch is not None:
            title += f', Epoch: {epoch}'
        ax.set_title(title)
        ax.set_xlabel('UMAP-1')
        ax.set_ylabel('UMAP-2')

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.close(fig)

    except Exception as e:
        print(f"Failed to generate UMAP visualization: {e}")
        traceback.print_exc()


def plot_roc_curves(probabilities, y_true, split=None, class_names=None, unique_classes=None, epoch=None, save_path=None):
    """Plot one-vs-rest ROC curves; class c uses probabilities[:, c] and class_names[c]."""
    try:
        probabilities = np.asarray(probabilities)
        y_true = np.asarray(y_true)

        if unique_classes is None:
            unique_classes = np.unique(y_true)

        n_classes = len(unique_classes)

        if class_names is None:
            class_names = [f"Class {i}" for i in range(probabilities.shape[1])]

        plt.figure(figsize=(10, 8))

        distinct_colors = ['#de69a1', '#21965e', '#5ef16c']

        auc_list = []

        for class_idx in unique_classes:
            c = int(class_idx)
            y_true_c = (y_true == c).astype(int)
            n_positive = np.sum(y_true_c)

            if n_positive > 0 and c < probabilities.shape[1]:
                fpr, tpr, _ = roc_curve(y_true_c, probabilities[:, c])
                auc_c = roc_auc_score(y_true_c, probabilities[:, c])
                auc_list.append(auc_c)

                class_name = class_names[c] if c < len(class_names) else f"Class {c}"

                color = distinct_colors[c % len(distinct_colors)]

                plt.plot(fpr, tpr, lw=2, color=color,
                        label=f'{class_name} (AUC = {auc_c:.3f}, n={n_positive})')

        plt.plot([0, 1], [0, 1], 'k--', lw=2, label="Random (AUC = 0.50)")

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')

        title_str = f"{n_classes}-Class ROC Curves"
        if split:
            title_str += f" - {split}"
        if epoch is not None:
            title_str += f" (Epoch: {epoch})"

        macro_auc = None
        if auc_list:
            macro_auc = np.mean(auc_list)
            title_str += f"\nMacro-AUC = {macro_auc:.3f}"

        plt.title(title_str)
        plt.legend(loc="lower right")
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        if macro_auc is not None:
            print(f"{split or 'Multi-Class'} ROC Macro-AUC: {macro_auc:.4f}")

    except Exception as e:
        print(f"Error plotting ROC curves: {e}")


def plot_pr_curves(probabilities, y_true, split=None, class_names=None, unique_classes=None, save_path=None):
    """Plot one-vs-rest precision-recall curves; class c uses probabilities[:, c] and class_names[c]."""
    try:
        probabilities = np.asarray(probabilities)
        y_true = np.asarray(y_true)

        if unique_classes is None:
            unique_classes = np.unique(y_true)

        if class_names is None:
            class_names = [f"Class {i}" for i in range(probabilities.shape[1])]

        plt.figure(figsize=(10, 8))

        distinct_colors = ['#de69a1', '#21965e', '#5ef16c']

        ap_list = []

        for class_idx in unique_classes:
            c = int(class_idx)
            y_binary = (y_true == c).astype(int)
            n_positive = np.sum(y_binary)

            if n_positive > 0:
                if c < probabilities.shape[1]:
                    precision, recall, _ = precision_recall_curve(y_binary, probabilities[:, c])
                    ap_score = average_precision_score(y_binary, probabilities[:, c])
                    ap_list.append(ap_score)

                    class_name = class_names[c] if c < len(class_names) else f"Class {c}"

                    color = distinct_colors[c % len(distinct_colors)]

                    plt.plot(recall, precision,
                            label=f'{class_name} (AP = {ap_score:.3f}, n={n_positive})',
                            linewidth=2, color=color)
                else:
                    print(f"Warning: No probability column for class {c}")
            else:
                print(f"Skipping class {c}: no positive samples")

        plt.xlabel('Recall')
        plt.ylabel('Precision')

        title_str = f"{len(unique_classes)}-Class Precision-Recall Curves"
        if split:
            title_str += f" - {split}"

        macro_ap = None
        if ap_list:
            macro_ap = np.mean(ap_list)
            title_str += f"\nMacro-AP = {macro_ap:.3f}"

        plt.title(title_str)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        if macro_ap is not None:
            print(f"{split or 'Multi-Class'} PR Macro-AP: {macro_ap:.4f}")

    except Exception as e:
        print(f"Error plotting PR curves: {e}")


def visualize_best_model_results(embeddings, labels, probabilities, predictions, targets, mcc, auc, epoch, config):
    """Save the UMAP, confusion-matrix, ROC and PR plots of the validation predictions to <run_dir>/plots."""
    plots_dir = os.path.join(config.get('run_dir', '.'), 'plots')
    plt.style.use('dark_background')

    embeddings_valid = False
    if embeddings and len(embeddings) > 0:
        embeddings_array = np.array(embeddings)
        if embeddings_array.ndim == 2 and embeddings_array.shape[1] > 1:
            embeddings_valid = True
        else:
            print(f"⚠️ Skipping UMAP visualization: embeddings have invalid shape {embeddings_array.shape}")
            print(f"   Expected 2D array (N_samples, embedding_dim), but got {embeddings_array.ndim}D array")
    else:
        print("⚠️ Skipping UMAP visualization: no embeddings available")

    if embeddings_valid:
        max_umap_samples = config.get('max_umap_samples', 3000)
        if len(embeddings) > max_umap_samples:
            print(f"Limiting UMAP visualization to {max_umap_samples} samples (out of {len(embeddings)})")
            indices = random.sample(range(len(embeddings)), max_umap_samples)
            embeddings_subset = [embeddings[i] for i in indices]
            labels_subset = [labels[i] for i in indices]
            probabilities_subset = np.array([probabilities[i] for i in indices])
            predictions_subset = [predictions[i] for i in indices]
            targets_subset = [targets[i] for i in indices]
        else:
            embeddings_subset = embeddings
            labels_subset = labels
            probabilities_subset = probabilities
            predictions_subset = predictions
            targets_subset = targets

        try:
            plot_umap_with_class_and_probabilities(
                embeddings=embeddings_subset,
                labels=labels_subset,
                probabilities=probabilities_subset,
                predictions=predictions_subset,
                targets=targets_subset,
                mcc=mcc,
                auc=auc,
                split="Val",
                epoch=epoch,
                seed=config["seed"],
                save_path=os.path.join(plots_dir, 'umap.png')
            )
        except Exception as e:
            print(f"Failed to generate UMAP visualization: {e}")

    try:
        unique_labels = np.unique(labels)
        conf_matrix = confusion_matrix(labels, predictions, labels=unique_labels)

        # row percentages
        row_sums = conf_matrix.sum(axis=1)[:, np.newaxis]
        row_sums[row_sums == 0] = 1
        conf_matrix_percent = conf_matrix.astype('float') / row_sums * 100

        plt.figure(figsize=(12, 9))

        mask = conf_matrix == 0

        class_labels = [CLASS_NAMES[int(c)] for c in unique_labels]
        ax = sns.heatmap(
            conf_matrix,
            annot=False,
            cmap='Blues',
            fmt='',
            xticklabels=class_labels,
            yticklabels=class_labels
        )

        for i in range(conf_matrix.shape[0]):
            for j in range(conf_matrix.shape[1]):
                if not mask[i, j]:
                    ax.text(j + 0.5, i + 0.5,
                        f"{conf_matrix[i, j]}\n({conf_matrix_percent[i, j]:.1f}%)",
                        ha="center", va="center",
                        fontsize=10,
                        color="black" if conf_matrix[i, j] < conf_matrix.max()/2 else "white")

        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f"Validation Confusion Matrix \n Val_AUC: {auc:.4f}, Val_MCC: {mcc:.4f}, epoch: {epoch}")

        plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Failed to generate confusion matrix: {e}")

    try:
        plot_roc_curves(
            probabilities=probabilities,
            y_true=labels,
            split="Val",
            class_names=CLASS_NAMES,
            epoch=epoch,
            save_path=os.path.join(plots_dir, 'roc_curves.png')
        )
    except Exception as e:
        print(f"Failed to generate ROC curves: {e}")

    try:
        plot_pr_curves(
            probabilities=probabilities,
            y_true=labels,
            split="Val",
            class_names=CLASS_NAMES,
            save_path=os.path.join(plots_dir, 'pr_curves.png')
        )
    except Exception as e:
        print(f"Failed to generate Precision-Recall curves: {e}")
