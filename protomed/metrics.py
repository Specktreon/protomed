"""Classification metrics and the confusion matrix figure, identical for every model."""

import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score

from protomed.data import CLASS_NAMES

# Expected on smoke subsets and rare bootstrap samples, where a class can be missing
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

SCORES: dict[str, Callable] = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "macro_f1": lambda y, p: f1_score(y, p, average="macro", zero_division=0),
}


@torch.no_grad()
def predict(logits_fn: Callable, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, predicted classes) over a dataloader."""
    labels, preds = [], []
    for x, y in loader:
        preds.append(logits_fn(x.to(device)).argmax(dim=1).cpu())
        labels.append(y.cpu())
    return torch.cat(labels).numpy(), torch.cat(preds).numpy()


def classification_metrics(labels: np.ndarray, preds: np.ndarray, n_boot: int = 1000) -> dict[str, Any]:
    """Point estimates with 95% bootstrap intervals (resampling test images, so training noise is NOT covered)."""
    rng = np.random.default_rng(0)
    resamples = [rng.integers(0, len(labels), len(labels)) for _ in range(n_boot)]
    out: dict[str, Any] = {"n_images": len(labels)}
    for name, score in SCORES.items():
        boot = [score(labels[i], preds[i]) for i in resamples]
        out[name] = float(score(labels, preds))
        out[f"{name}_ci95"] = [float(q) for q in np.percentile(boot, [2.5, 97.5])]
    classes = range(len(CLASS_NAMES))
    recalls = recall_score(labels, preds, labels=classes, average=None, zero_division=0)
    out["recall_per_class"] = {name: float(r) for name, r in zip(CLASS_NAMES, recalls)}
    out["confusion_matrix"] = confusion_matrix(labels, preds, labels=classes).tolist()
    return out


def plot_confusion_matrix(matrix: list[list[int]], title: str, path: Path) -> None:
    """Row-normalised colours (recall), raw counts as text."""
    counts = np.array(matrix)
    share = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150)
    image = ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i, j in np.ndindex(*counts.shape):
        if counts[i, j]:
            ax.text(j, i, counts[i, j], ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.45 else "#191919")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label="Share of the true class")
    bar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
