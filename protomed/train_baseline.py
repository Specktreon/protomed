"""Fine-tune the baseline CNN and evaluate it on the test set.

Usage:  python -m protomed.train_baseline [--smoke]
        python -m protomed.train_baseline --seed 43 --name baseline_seed43
Writes: runs/<name>/model.pth, results/<name>.json, and results/figures/baseline_confusion_matrix.png (default name only)
"""

import argparse
import time
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import get_model

from protomed import ROOT
from protomed.data import CLASS_NAMES, get_dataloaders, smoke_dataset_config
from protomed.metrics import classification_metrics, plot_confusion_matrix, predict
from protomed.utils import get_device, load_yaml, provenance, results_dir, save_json, set_seed

CHECKPOINT = ROOT / "runs" / "baseline" / "model.pth"


def build_baseline(arch: str = "resnet18", weights: str | None = None) -> nn.Module:
    model = get_model(arch, weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def load_baseline(device: str, checkpoint=CHECKPOINT) -> nn.Module:
    model = build_baseline()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def train(model: nn.Module, loaders: dict, config: dict[str, Any], device: str, checkpoint) -> list[dict]:
    """Train and keep the epoch with the best validation accuracy (the test set is never looked at here)."""
    epochs, steps = config["num_epochs"], len(loaders["train_set"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps)
    history, best = [], -1.0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        start, total_loss = time.time(), 0.0
        model.train()
        for x, y in loaders["train_set"]:
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        labels, preds = predict(model.eval(), loaders["val_set"], device)
        val_accuracy = float((labels == preds).mean())
        history.append({"epoch": epoch, "train_loss": total_loss / steps, "val_accuracy": val_accuracy})
        print(f"epoch {epoch}: loss {total_loss / steps:.4f}, val acc {val_accuracy:.4f}, "
              f"{time.time() - start:.0f}s", flush=True)
        if val_accuracy > best:
            best = val_accuracy
            torch.save(model.state_dict(), checkpoint)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the baseline CNN")
    parser.add_argument("--name", default="baseline", help="name of the run and of its result file")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, 64x64 images, one epoch, no download")
    parser.add_argument("--data-root", help="override the dataset folder of configs/dataset.yml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device(args.device)
    set_seed(args.seed)
    config = load_yaml(ROOT / "configs" / "baseline.yml")
    data_config = load_yaml(ROOT / "configs" / "dataset.yml")
    checkpoint = ROOT / "runs" / args.name / "model.pth"
    if args.smoke:
        config.update(weights=None, num_epochs=1)
        data_config = smoke_dataset_config(data_config)
        checkpoint = ROOT / "runs" / "smoke" / args.name / "model.pth"
    if args.data_root:
        for split in data_config.values():
            split["params"]["root"] = args.data_root

    loaders = get_dataloaders(data_config, device, args.smoke)
    model = build_baseline(config["arch"], config["weights"]).to(device)
    start = time.time()
    history = train(model, loaders, config, device, checkpoint)
    minutes = (time.time() - start) / 60

    model = load_baseline(device, checkpoint)
    metrics = classification_metrics(*predict(model, loaders["test_set"], device))
    out = results_dir(args.smoke)
    save_json({"model": "ResNet-18 baseline", "test": metrics, "history": history, "train_minutes": minutes,
               "run": provenance(config, args.seed, device)}, out / f"{args.name}.json")
    if args.name == "baseline":
        plot_confusion_matrix(metrics["confusion_matrix"], "ResNet-18 baseline, test set",
                              out / "figures" / "baseline_confusion_matrix.png")
    print({k: metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")})


if __name__ == "__main__":
    main()
