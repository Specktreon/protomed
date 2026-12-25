"""Explanations given by the ProtoPNet model itself: which training patches does this image look like?

Usage:  python -m protomed.prototypes [--name protopnet] [--smoke]
Writes: results/figures/<name>_gallery.jpg         test images with their closest prototypes
        results/figures/<name>_gallery_errors.jpg  same, for misclassified images
        results/figures/<name>_all_prototypes.jpg  every prototype of the model
        results/<name>_prototypes.json             purity and diversity of the prototypes
"""

import argparse
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.utils.data import DatasetManager
from cabrnet.core.utils.save import load_projection_info
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_auc_score

from protomed import ROOT
from protomed.data import CLASS_NAMES, sampling_ratio
from protomed.gradcam import overlay, to_rgb
from protomed.train_baseline import load_baseline
from protomed.train_proto import load_proto
from protomed.utils import get_device, load_yaml, provenance, results_dir, save_json

PROTOPNET_DIR = ROOT / "runs" / "protopnet" / "final"
BOX = "#f47230"


@dataclass
class Match:
    """One line of the explanation "this looks like that"."""

    proto_idx: int
    class_idx: int
    similarity: float  # highest similarity between the prototype and any location of the image
    contribution: float  # similarity x last-layer weight, summed over copies: what is really added to the class score
    copies: int  # number of prototypes that hold this same patch
    location: tuple[int, int]  # (row, column) of that location in the feature map
    similarity_map: np.ndarray  # full map, feature map resolution


def group_copies(model: CaBRNet, prototypes: list[int]) -> list[list[int]]:
    """Group prototypes that became the same training patch after the push step (their vectors are identical)."""
    groups: dict[bytes, list[int]] = {}
    for p in prototypes:
        groups.setdefault(model.classifier.prototypes[p].detach().cpu().numpy().tobytes(), []).append(p)
    return list(groups.values())


@torch.no_grad()
def explain(model: CaBRNet, x: torch.Tensor, k: int = 3) -> tuple[torch.Tensor, list[Match]]:
    """Return (logits, the k cases of the predicted class that add most to its score) for one image (1, 3, H, W).

    Copies of the same patch are shown once, with their contributions added. This changes the display, not the sum.
    """
    maps = model.similarities(x)[0]  # (P, h, w)
    scores = maps.flatten(1).max(dim=1)
    weights = model.classifier.last_layer.weight
    logits = weights @ scores.values
    target = int(logits.argmax())
    contributions = weights[target] * scores.values
    own = torch.nonzero(model.classifier.proto_class_map[:, target]).flatten().tolist()
    matches = [
        Match(
            proto_idx=group[0],
            class_idx=target,
            similarity=float(scores.values[group[0]]),
            contribution=float(contributions[group].sum()),
            copies=len(group),
            location=divmod(int(scores.indices[group[0]]), maps.shape[-1]),
            similarity_map=maps[group[0]].cpu().numpy(),
        )
        for group in group_copies(model, own)
    ]
    return logits, sorted(matches, key=lambda m: -m.contribution)[:k]


@torch.no_grad()
def evidence_map(model: CaBRNet, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Summarise the explanation of each image as one map (N, H, W), comparable with a Grad-CAM map.

    Sum of the similarity maps of the target class's prototypes, weighted by their last-layer weights, then upsampled
    with the same bilinear interpolation as Grad-CAM.
    """
    maps = model.similarities(x)  # (N, P, h, w)
    class_map = model.classifier.proto_class_map.t()[target]  # (N, P)
    weights = model.classifier.last_layer.weight[target].clamp(min=0) * class_map
    evidence = torch.einsum("np,nphw->nhw", weights, maps)[:, None]
    return F.interpolate(evidence, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


class PrototypeSources:
    """Where each prototype comes from: after the push step, a prototype IS a patch of a training image."""

    def __init__(self, directory, smoke: bool = False) -> None:
        self.info = {int(p["proto_idx"]): p for p in load_projection_info(str(directory / "projection_info.csv"))}
        config = load_yaml(directory / "dataset.yml")
        # Same subsampling as during training, otherwise the stored image indices would point to other images
        datasets = DatasetManager.get_datasets(config, sampling_ratio=sampling_ratio(config, smoke))
        self.projection_set = datasets["projection_set"]["dataset"]
        self.test_set = datasets["test_set"]["dataset"]

    def image(self, proto_idx: int) -> np.ndarray:
        """Source training image of a prototype, as RGB in [0, 1]."""
        return to_rgb(self.projection_set[int(self.info[proto_idx]["img_idx"])][0])

    def location(self, proto_idx: int) -> tuple[int, int]:
        return int(self.info[proto_idx]["h"]), int(self.info[proto_idx]["w"])


def draw_box(ax, location: tuple[int, int], grid: int, image_size: int) -> None:
    """Outline one cell of the feature map. The receptive field is larger: the box shows position, not exact extent."""
    cell = image_size / grid
    row, col = location
    ax.add_patch(Rectangle((col * cell, row * cell), cell, cell, fill=False, edgecolor=BOX, linewidth=2))


def plot_gallery(model: CaBRNet, sources: PrototypeSources, indices: list[int], path, device: str, k: int = 3) -> None:
    """One row per test image: the image, then for each of its k best prototypes the source patch and similarity map."""
    fig, axes = plt.subplots(len(indices), 1 + 2 * k, figsize=(1.9 * (1 + 2 * k), 2.25 * len(indices)), dpi=120,
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for row, index in zip(axes, indices):
        tensor, label = sources.test_set[index]
        logits, matches = explain(model, tensor[None].to(device), k)
        image, pred = to_rgb(tensor), int(logits.argmax())
        row[0].imshow(image)
        row[0].set_title(f"Test image {index}\ntrue: {CLASS_NAMES[label]}\npred: {CLASS_NAMES[pred]}",
                         fontsize=8, loc="left")
        for rank, match in enumerate(matches):
            grid = match.similarity_map.shape[0]
            this, that = row[1 + 2 * rank], row[2 + 2 * rank]
            heat = F.interpolate(torch.tensor(match.similarity_map)[None, None], size=image.shape[:2],
                                 mode="bilinear", align_corners=False)[0, 0].numpy()
            this.imshow(overlay(image, heat))
            draw_box(this, match.location, grid, image.shape[0])
            this.set_title(f"this looks like...\nsimilarity {match.similarity:.2f}\nadds {match.contribution:.2f}",
                           fontsize=8, loc="left")
            that.imshow(sources.image(match.proto_idx))
            draw_box(that, sources.location(match.proto_idx), grid, image.shape[0])
            copies = f" (x{match.copies})" if match.copies > 1 else ""
            that.set_title(f"...that\nprototype {match.proto_idx}{copies}\n{CLASS_NAMES[match.class_idx]}",
                           fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(path, pil_kwargs={"quality": 88})
    plt.close(fig)


def plot_all_prototypes(model: CaBRNet, sources: PrototypeSources, purity: dict[int, float], grid: int, path) -> None:
    """One row per class: every distinct prototype, how many copies it has, and its purity."""
    class_map = model.prototype_class_mapping
    rows = [group_copies(model, np.flatnonzero(class_map[:, c]).tolist()) for c in range(len(CLASS_NAMES))]
    columns = max(len(groups) for groups in rows)
    fig, axes = plt.subplots(len(rows), columns, figsize=(1.45 * columns, 1.75 * len(rows)), dpi=130,
                             squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for row, groups, name in zip(axes, rows, CLASS_NAMES):
        for ax, group in zip(row, sorted(groups, key=len, reverse=True)):
            image = sources.image(group[0])
            ax.imshow(image)
            draw_box(ax, sources.location(group[0]), grid, image.shape[0])
            copies = f" (x{len(group)})" if len(group) > 1 else ""
            ax.set_title(f"P{group[0]}{copies}, {purity[group[0]]:.0%}", fontsize=7, loc="left")
        row[0].text(0, 1.17, name, transform=row[0].transAxes, fontsize=9, weight="bold")
    fig.suptitle("Prototypes by class: matched position (box), number of copies, purity on test images",
                 fontsize=9, x=0.01, ha="left")
    fig.savefig(path, pil_kwargs={"quality": 88})
    plt.close(fig)


@torch.no_grad()
def collect(model: CaBRNet, loader, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Labels, predictions, similarity of every prototype for all images (N, P), and the side of the feature map."""
    labels, preds, scores, grid = [], [], [], 0
    for x, y in loader:
        maps = model.similarities(x.to(device))
        grid = maps.shape[-1]
        best = maps.flatten(2).max(dim=2).values
        scores.append(best.cpu())
        preds.append((best @ model.classifier.last_layer.weight.t()).argmax(dim=1).cpu())
        labels.append(y.cpu())
    return torch.cat(labels).numpy(), torch.cat(preds).numpy(), torch.cat(scores).numpy(), grid


def prototype_statistics(model: CaBRNet, projection_info: list[dict], labels: np.ndarray, scores: np.ndarray,
                         grid: int, top: int = 10) -> dict[str, Any]:
    """Simple checks of prototype quality.

    Purity: among the ``top`` images most similar to a prototype, the share that belongs to its class.
    Own-class nearest: share of images whose most similar prototype belongs to their own class.
    Diversity: how many distinct training patches and images the prototypes use after the push step.
    Border: prototypes taken from the outer ring of the feature map, where there is usually no cell to look at.
    """
    owner = model.prototype_class_mapping.argmax(axis=1)
    purity = {}
    for p in range(model.num_prototypes):
        nearest = np.argsort(-scores[:, p])[:top]
        purity[p] = float((labels[nearest] == owner[p]).mean())
    patches = [(int(i["img_idx"]), int(i["h"]), int(i["w"])) for i in projection_info]
    return {
        "num_prototypes": model.num_prototypes,
        "prototypes_per_class": {n: int(c) for n, c in zip(CLASS_NAMES, model.prototype_class_mapping.sum(axis=0))},
        "distinct_patches": len(set(patches)),
        "distinct_images": len({p[0] for p in patches}),
        "border_prototypes": sum(h in (0, grid - 1) or w in (0, grid - 1) for _, h, w in patches),
        "own_class_nearest": float((owner[scores.argmax(axis=1)] == labels).mean()),
        f"mean_purity_top{top}": float(np.mean(list(purity.values()))),
        f"purity_top{top}": purity,
    }


def warning_signals(model: CaBRNet, baseline: torch.nn.Module, loader, scores: np.ndarray, device: str) -> dict[str, Any]:
    """Which value announces an error best? ProtoPNet's similarity, its softmax confidence, or the CNN's confidence.

    AUROC: probability that a random correct prediction has a higher value than a random wrong one (0.5 = useless).
    Each model is judged on its own errors, so the two models are not scored on the same images.
    """

    def summary(value: torch.Tensor, correct: torch.Tensor) -> dict[str, float]:
        if correct.all() or not correct.any():
            return {}
        return {"median_when_correct": float(value[correct].median()), "median_when_wrong": float(value[~correct].median()),
                "auroc": float(roc_auc_score(correct, value)), "num_wrong": int((~correct).sum())}

    labels = torch.cat([y for _, y in loader])
    with torch.no_grad():
        cnn = torch.cat([baseline(x.to(device)).softmax(dim=1).cpu() for x, _ in loader]).max(dim=1)
    similarity = torch.tensor(scores)
    proto = (similarity @ model.classifier.last_layer.weight.detach().cpu().t()).softmax(dim=1).max(dim=1)
    own_class = torch.tensor(model.prototype_class_mapping)[:, proto.indices].t() == 1
    closest = similarity.masked_fill(~own_class, float("-inf")).max(dim=1).values
    return {
        "protopnet_similarity": summary(closest, proto.indices == labels),
        "protopnet_softmax": summary(proto.values, proto.indices == labels),
        "baseline_softmax": summary(cnn.values, cnn.indices == labels),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Figures and statistics of the ProtoPNet prototypes")
    parser.add_argument("--name", default="protopnet", help="run name given to protomed.train_proto")
    parser.add_argument("--no-figures", action="store_true", help="only write the statistics")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device(args.device)
    directory = ROOT / "runs" / ("smoke" if args.smoke else ".") / args.name / "final"
    model, sources = load_proto(directory, device), PrototypeSources(directory, args.smoke)
    test_loader = torch.utils.data.DataLoader(sources.test_set, batch_size=64)
    labels, preds, scores, grid = collect(model, test_loader, device)
    stats = prototype_statistics(model, list(sources.info.values()), labels, scores, grid)
    checkpoint = ROOT / "runs" / ("smoke" if args.smoke else ".") / "baseline" / "model.pth"
    stats["warning_signals"] = warning_signals(model, load_baseline(device, checkpoint), test_loader, scores, device)
    out = results_dir(args.smoke)
    save_json({**stats, "run": provenance({"checkpoint": str(directory.relative_to(ROOT))}, args.seed, device)},
              out / f"{args.name}_prototypes.json")

    print({k: v for k, v in stats.items() if k != "purity_top10"})
    if args.no_figures:
        return

    # Random choice with a fixed seed: one correct image per class, then up to eight errors
    rng = np.random.default_rng(args.seed)
    correct = [int(rng.choice(ids)) for c in range(len(CLASS_NAMES))
               if len(ids := np.flatnonzero((labels == c) & (preds == c)))]
    wrong = rng.permutation(np.flatnonzero(labels != preds))[:8].tolist()
    figures = out / "figures"
    plot_all_prototypes(model, sources, stats["purity_top10"], grid, figures / f"{args.name}_all_prototypes.jpg")
    for indices, name in ((correct, "gallery"), (wrong, "gallery_errors")):
        if indices:
            plot_gallery(model, sources, indices, figures / f"{args.name}_{name}.jpg", device)


if __name__ == "__main__":
    main()
