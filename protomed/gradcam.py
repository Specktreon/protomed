"""Grad-CAM (Selvaraju et al., 2017), and the figure of correct and wrong baseline predictions.

Usage:  python -m protomed.gradcam [--smoke]
Writes: results/figures/gradcam_correct_and_wrong.jpg
"""

import argparse
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from protomed import ROOT
from protomed.data import CLASS_NAMES, get_dataloaders, smoke_dataset_config
from protomed.metrics import predict
from protomed.train_baseline import CHECKPOINT, load_baseline
from protomed.utils import get_device, load_yaml, results_dir

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def split_resnet(model: nn.Module) -> tuple[Callable, Callable]:
    """Cut a torchvision ResNet after its last convolutional block: (image -> feature map, feature map -> logits)."""
    features = nn.Sequential(*list(model.children())[:-2])
    return features, lambda maps: model.fc(torch.flatten(model.avgpool(maps), 1))


def split_protopnet(model: nn.Module) -> tuple[Callable, Callable]:
    """Same cut for a CaBRNet ProtoPNet: everything after the backbone (add-on, prototypes, last layer) is the head."""
    extractor = model.extractor
    return (lambda x: extractor.convnet(x)["convnet"],
            lambda maps: model.classifier(extractor.add_on(maps))[0])


def grad_cam(features: Callable, head: Callable, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return one map per image, shape (N, H, W), upsampled to the image size (not normalised).

    1. gradient of the target logit with respect to the last feature map;
    2. average it over space: one importance weight per channel;
    3. weighted sum of the channels, keeping only positive evidence.
    """
    with torch.enable_grad():
        maps = features(x).detach().requires_grad_(True)
        score = head(maps).gather(1, target[:, None]).sum()
        gradients = torch.autograd.grad(score, maps)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * maps).sum(dim=1, keepdim=True)).detach()
    return F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def normalize_map(heatmap: np.ndarray) -> np.ndarray:
    span = heatmap.max() - heatmap.min()
    return (heatmap - heatmap.min()) / span if span > 0 else np.zeros_like(heatmap)


def to_rgb(x: torch.Tensor) -> np.ndarray:
    """Undo the ImageNet normalisation of one image tensor, for display."""
    return (x.cpu().numpy().transpose(1, 2, 0) * STD + MEAN).clip(0, 1)


def overlay(image: np.ndarray, heatmap: np.ndarray, strength: float = 0.75) -> np.ndarray:
    """Blend a heatmap over an RGB image in [0, 1]. Opacity follows the evidence: untouched pixels = no evidence."""
    heat = normalize_map(heatmap)[..., None]
    return (1 - strength * heat) * image + strength * heat * plt.get_cmap("viridis")(heat[..., 0])[..., :3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM figure for the baseline")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=6, help="images per row")
    args = parser.parse_args()

    device = get_device(args.device)
    config = load_yaml(ROOT / "configs" / "dataset.yml")
    checkpoint = CHECKPOINT
    if args.smoke:
        config = smoke_dataset_config(config)
        checkpoint = ROOT / "runs" / "smoke" / "baseline" / "model.pth"
    if args.data_root:
        for split in config.values():
            split["params"]["root"] = args.data_root
    model = load_baseline(device, checkpoint)
    loader = get_dataloaders(config, device, args.smoke)["test_set"]
    labels, preds = predict(model, loader, device)

    # Random choice with a fixed seed: the examples are not hand-picked
    rng = np.random.default_rng(args.seed)
    rows = {"Correct": np.flatnonzero(labels == preds), "Wrong": np.flatnonzero(labels != preds)}
    fig, axes = plt.subplots(4, args.n, figsize=(2.1 * args.n, 9.8), dpi=130, squeeze=False,
                             layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for row, (kind, indices) in enumerate(rows.items()):
        for col, index in enumerate(rng.permutation(indices)[: args.n]):
            x = loader.dataset[int(index)][0][None].to(device)
            cam = grad_cam(*split_resnet(model), x, torch.tensor([preds[index]], device=device))[0].cpu().numpy()
            image = to_rgb(x[0])
            axes[2 * row, col].imshow(image)
            axes[2 * row, col].set_title(f"{kind}\ntrue: {CLASS_NAMES[labels[index]]}\n"
                                         f"pred: {CLASS_NAMES[preds[index]]}", fontsize=8, loc="left")
            axes[2 * row + 1, col].imshow(overlay(image, cam))
    fig.suptitle("Baseline predictions and Grad-CAM for the predicted class (yellow = strong evidence)",
                 fontsize=11, x=0.01, ha="left")
    path = results_dir(args.smoke) / "figures" / "gradcam_correct_and_wrong.jpg"
    fig.savefig(path, pil_kwargs={"quality": 88})
    print(f"{len(rows['Correct'])} correct, {len(rows['Wrong'])} wrong. Saved {path}")


if __name__ == "__main__":
    main()
