"""Are the explanations faithful? Deletion and insertion curves (Petsiuk et al., RISE, 2018).

Usage:  python -m protomed.faithfulness [--smoke]
        python -m protomed.faithfulness --models _seed43   # runs/baseline_seed43 and runs/protopnet_seed43
Writes: results/faithfulness<models>.json, and results/figures/faithfulness_curves.png (default models only)

Deletion:  replace pixels by the ImageNet mean colour, most important first. A faithful map makes the class probability
           collapse quickly, so a LOW area under the curve (AUC) is good.
Insertion: start from a heavily blurred image and restore pixels, most important first. HIGH AUC is good.

AUCs of two different models are not directly comparable, because each model reacts in its own way to damaged images.
Each model is therefore also tested with two controls that ignore the model: a random map and a centred Gaussian
(the cell is nearly always in the middle of a BloodMNIST image). A map is only convincing if it beats both.
"""

import argparse
import time
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from cabrnet.core.visualization.visualizer import SimilarityVisualizer
from PIL import Image
from torchvision.transforms.functional import gaussian_blur

from protomed import ROOT
from protomed.gradcam import grad_cam, split_protopnet, split_resnet, to_rgb
from protomed.prototypes import PrototypeSources, evidence_map, explain
from protomed.train_baseline import load_baseline
from protomed.train_proto import load_proto
from protomed.utils import get_device, provenance, results_dir, save_json, set_seed

STEPS = 32  # pixels are removed or restored in 32 equal groups
BLUR_SIGMA = 20.0  # for 224x224 images; scaled with the image size

STYLE = {  # colour follows the method in every panel; the two controls are grey
    "Grad-CAM": ("#257de0", "-"),
    "Prototype similarity": ("#f47230", "-"),
    "Prototype PRP": ("#00b894", "-"),
    "Centre (control)": ("#666666", "--"),
    "Random (control)": ("#a8a8a8", "--"),
}


@torch.no_grad()
def curve(probability: Callable, start: torch.Tensor, end: torch.Tensor, order: torch.Tensor) -> np.ndarray:
    """Probability of the target class while the pixels of ``start`` are replaced by those of ``end``.

    start, end: (3, H, W). order: pixel indices, most important first. Returns STEPS + 1 values.
    """
    n = order.numel()
    rank = torch.empty_like(order)
    rank[order] = torch.arange(n, device=order.device)
    thresholds = torch.linspace(0, n, STEPS + 1, device=order.device)[:, None]
    replaced = (rank[None] < thresholds).view(-1, 1, *start.shape[1:])
    return probability(torch.where(replaced, end[None], start[None])).cpu().numpy()


def auc(values: np.ndarray) -> float:
    return float(np.trapezoid(values, dx=1 / (len(values) - 1)))


def pixel_order(heatmap: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Sort pixels by decreasing importance. Ties (e.g. the zeros of Grad-CAM) are broken at random."""
    shuffle = torch.randperm(heatmap.numel(), generator=generator).to(heatmap.device)
    return shuffle[heatmap.flatten()[shuffle].argsort(descending=True, stable=True)]


def centre_map(size: int) -> torch.Tensor:
    axis = torch.linspace(-1, 1, size)
    return torch.exp(-(axis[None] ** 2 + axis[:, None] ** 2))


def prp_map(model, visualizer: SimilarityVisualizer, image, x: torch.Tensor, device: str) -> torch.Tensor:
    """Pixel-level version of the prototype evidence, using CaBRNet's Prototype Relevance Propagation.

    Sum over the 3 prototypes shown to the user, weighted by what each one adds to the class score.
    """
    total = np.zeros(x.shape[-2:], dtype=np.float32)
    for match in explain(model, x, k=3)[1]:
        attribution = visualizer.get_attribution(image, x, match.proto_idx, device, location="max")
        total += max(match.contribution, 0) * attribution
    return torch.tensor(total, device=device)


def stratified_indices(labels: np.ndarray, per_class: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(i) for c in np.unique(labels) for i in rng.permutation(np.flatnonzero(labels == c))[:per_class]]


def mean_ci(values: np.ndarray) -> dict:
    """Mean and 95% bootstrap interval over images."""
    rng = np.random.default_rng(0)
    boot = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(q) for q in np.percentile(boot, [2.5, 97.5])]}


def plot_curves(curves: dict, path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), dpi=140, sharex=True, sharey=True)
    fraction = np.linspace(0, 100, STEPS + 1)
    for row, (model_name, methods) in zip(axes, curves.items()):
        for ax, kind in zip(row, ("deletion", "insertion")):
            for method, values in methods.items():
                color, line = STYLE[method]
                ax.plot(fraction, values[kind], color=color, linestyle=line, linewidth=2, label=method)
            better = "lower is better" if kind == "deletion" else "higher is better"
            ax.set_title(f"{model_name}: {kind} ({better})", loc="left", fontsize=10)
            ax.grid(color="#e6e6e6", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#cccccc")
            ax.tick_params(length=0, colors="#666666")
            ax.set_ylim(0, 1.02)
            ax.set_xlim(0, 100)
        row[1].legend(frameon=False, fontsize=9, loc="lower right")
        row[0].set_ylabel("Probability of the predicted class")
    axes[1, 0].set_xlabel("Pixels removed (%)")
    axes[1, 1].set_xlabel("Pixels restored (%)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deletion / insertion evaluation of the explanations")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", default="", help="suffix of the run names to evaluate, e.g. _seed43")
    parser.add_argument("--per-class", type=int, default=100, help="test images per class")
    args = parser.parse_args()

    device = get_device(args.device)
    set_seed(args.seed)
    directory = ROOT / "runs" / f"protopnet{args.models}" / "final"
    checkpoint = ROOT / "runs" / f"baseline{args.models}" / "model.pth"
    if args.smoke:
        args.per_class = 1
        directory = ROOT / "runs" / "smoke" / "protopnet" / "final"
        checkpoint = ROOT / "runs" / "smoke" / "baseline" / "model.pth"
    baseline, protopnet = load_baseline(device, checkpoint), load_proto(directory, device)
    dataset = PrototypeSources(directory, args.smoke).test_set
    # A separate copy of the model, because PRP rewrites its layers
    visualizer = SimilarityVisualizer.build_from_config(
        str(ROOT / "configs" / "protopnet" / "visualization_prp.yml"), load_proto(directory, device))

    labels = np.array([dataset[i][1] for i in range(len(dataset))])
    indices = stratified_indices(labels, args.per_class, args.seed)
    models = {
        "ResNet-18 baseline": (baseline, split_resnet(baseline)),
        "ProtoPNet": (lambda x: protopnet(x)[0], split_protopnet(protopnet)),
    }
    generator = torch.Generator().manual_seed(args.seed)
    curves: dict = {name: {} for name in models}
    blurred_probability: dict = {name: [] for name in models}
    start = time.time()
    for count, index in enumerate(indices):
        x = dataset[index][0][None].to(device)
        size = x.shape[-1]
        sigma = BLUR_SIGMA * size / 224
        blurred = gaussian_blur(x, kernel_size=2 * int(2 * sigma) + 1, sigma=sigma)[0]
        mean_colour = torch.zeros_like(x[0])  # zero = ImageNet mean after normalisation
        for name, (model, split) in models.items():
            with torch.no_grad():
                target = model(x).argmax(dim=1)
            maps = {"Grad-CAM": grad_cam(*split, x, target)[0]}
            if name == "ProtoPNet":
                maps["Prototype similarity"] = evidence_map(protopnet, x, target)[0]
                image = Image.fromarray((to_rgb(x[0]) * 255).astype(np.uint8))
                maps["Prototype PRP"] = prp_map(protopnet, visualizer, image, x, device)
            maps["Centre (control)"] = centre_map(size).to(device)
            maps["Random (control)"] = torch.rand(size // 32, size // 32, generator=generator).to(device)
            maps["Random (control)"] = torch.nn.functional.interpolate(
                maps["Random (control)"][None, None], size=(size, size), mode="bilinear")[0, 0]

            def probability(batch, model=model, target=target):
                return model(batch).softmax(dim=1)[:, target.item()]

            for method, heatmap in maps.items():
                order = pixel_order(heatmap, generator)
                stored = curves[name].setdefault(method, {"deletion": [], "insertion": []})
                stored["deletion"].append(curve(probability, x[0], mean_colour, order))
                stored["insertion"].append(curve(probability, blurred, x[0], order))
            blurred_probability[name].append(float(curves[name]["Grad-CAM"]["insertion"][-1][0]))
        if count % 100 == 0:
            print(f"{count}/{len(indices)} images, {time.time() - start:.0f}s", flush=True)

    results: dict = {}
    for name, methods in curves.items():
        results[name] = {}
        aucs = {m: {k: np.array([auc(c) for c in v[k]]) for k in v} for m, v in methods.items()}
        for method, values in aucs.items():
            gain = values["insertion"] - values["deletion"]
            results[name][method] = {
                "deletion_auc": mean_ci(values["deletion"]),
                "insertion_auc": mean_ci(values["insertion"]),
                "insertion_minus_deletion": mean_ci(gain),
                # paired on the same images, so much more precise than comparing two separate intervals
                "gain_over_centre": mean_ci(gain - (aucs["Centre (control)"]["insertion"]
                                                    - aucs["Centre (control)"]["deletion"])),
            }
    out = results_dir(args.smoke)
    mean_curves = {n: {m: {k: np.mean(v[k], axis=0) for k in v} for m, v in ms.items()} for n, ms in curves.items()}
    save_json({
        "n_images": len(indices), "steps": STEPS, "blur_sigma": BLUR_SIGMA,
        "mean_probability_on_blurred_image": {n: float(np.mean(v)) for n, v in blurred_probability.items()},
        "results": results,
        "mean_curves": {n: {m: {k: c.round(4).tolist() for k, c in v.items()} for m, v in ms.items()}
                        for n, ms in mean_curves.items()},
        "run": provenance({"per_class": args.per_class, "protopnet": str(directory.relative_to(ROOT))}, args.seed, device),
    }, out / f"faithfulness{args.models}.json")
    if not args.models:
        plot_curves(mean_curves, out / "figures" / "faithfulness_curves.png")
    for name, methods in results.items():
        for method, r in methods.items():
            print(f"{name:20s} {method:22s} del {r['deletion_auc']['mean']:.3f}  ins {r['insertion_auc']['mean']:.3f}")


if __name__ == "__main__":
    main()
