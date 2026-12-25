"""Train a prototype model with CaBRNet and evaluate it on the test set.

Usage:  python -m protomed.train_proto protopnet [--smoke]
        python -m protomed.train_proto prototree [--smoke]
        python -m protomed.train_proto protopnet --separation -0.08 --name protopnet_reference
Writes: runs/<name>/{best,final}/ (CaBRNet checkpoints), results/<name>.json, and a confusion matrix
        (default name only).

The model, data, optimisers, training loop, push step and pruning all come from CaBRNet. The only step done here
is the fine-tuning of ProtoPNet's last layer after pruning (see `finetune_last_layer`).
"""

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.utils.optimizers import OptimizerManager
from cabrnet.core.utils.train import training_loop

from protomed import ROOT
from protomed.data import get_dataloaders, smoke_dataset_config
from protomed.metrics import classification_metrics, plot_confusion_matrix, predict
from protomed.utils import get_device, load_yaml, provenance, results_dir, save_json, set_seed

TITLES = {"protopnet": "ProtoPNet (CaBRNet)", "prototree": "ProtoTree (CaBRNet)"}


def load_proto(directory: str | Path, device: str) -> CaBRNet:
    """Rebuild a CaBRNet model from a checkpoint directory."""
    directory = Path(directory)
    model = CaBRNet.build_from_config(
        config=str(directory / "model_arch.yml"), state_dict_path=str(directory / "model_state.pth")
    )
    return model.to(device).eval()


def smoke_proto_config(arch: str, model_config: dict[str, Any], training: dict[str, Any]) -> None:
    """One epoch per training phase, no pretrained weights, and every phase still executed."""
    model_config["extractor"]["backbone"]["weights"] = "None"  # CaBRNet expects this string for random weights
    warmup, main = training["periods"].values()
    warmup["epoch_range"], main["epoch_range"] = [0, 0], [1, 1]
    training["num_epochs"] = 2
    training["epilogue"]["pruning_threshold"] = 0  # pruning an untrained model could leave nothing
    if arch == "protopnet":
        training["auxiliary_info"]["projection_config"] = {"start_epoch": 1, "frequency": 1, "num_ft_epochs": 1}
        training["final_finetuning"]["num_epochs"] = 1


def finetune_last_layer(model: CaBRNet, loaders: dict, config: dict[str, Any], device: str) -> None:
    """Re-train only the last layer of a pruned ProtoPNet.

    CaBRNet 1.2 also offers this in its epilogue, but pruning replaces ``last_layer`` by a new module while the
    optimizer still points to the old one, so the new weights never change (checked in tests/test_models.py).
    """
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.classifier.last_layer.weight.requires_grad = True
    optimizer = torch.optim.Adam(model.classifier.last_layer.parameters(), lr=config["lr"])
    for _ in range(config["num_epochs"]):
        model._train_epoch(loaders, optimizer, device=device)


def accuracies(model: CaBRNet, loaders: dict, device: str) -> dict[str, float]:
    out = {}
    for name in ("val_set", "test_set"):
        labels, preds = predict(lambda x: model(x)[0], loaders[name], device)
        out[name.replace("_set", "_accuracy")] = float((labels == preds).mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a prototype model with CaBRNet")
    parser.add_argument("arch", choices=TITLES)
    parser.add_argument("--name", help="name of the run and of its result files (default: the architecture)")
    parser.add_argument("--separation", type=float, help="override ProtoPNet's separation weight")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, 64x64 images, one epoch per phase")
    parser.add_argument("--data-root", help="override the dataset folder of configs/dataset.yml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    name = args.name or args.arch
    device = get_device(args.device)
    set_seed(args.seed)
    model_config = load_yaml(ROOT / "configs" / args.arch / "model_arch.yml")
    training = load_yaml(ROOT / "configs" / args.arch / "training.yml")
    data_config = load_yaml(ROOT / "configs" / "dataset.yml")
    if args.separation is not None:
        training["auxiliary_info"]["loss_coefficients"]["separability"] = args.separation
    run_dir = ROOT / "runs" / name
    if args.smoke:
        smoke_proto_config(args.arch, model_config, training)
        data_config = smoke_dataset_config(data_config)
        run_dir = ROOT / "runs" / "smoke" / name
    if args.data_root:
        for split in data_config.values():
            split["params"]["root"] = args.data_root
    shutil.rmtree(run_dir, ignore_errors=True)
    config_record = {"model_arch": load_yaml(ROOT / "configs" / args.arch / "model_arch.yml"), "training": training}

    loaders = get_dataloaders(data_config, device, args.smoke)
    model = CaBRNet.build_from_config(config=model_config, seed=args.seed)
    model.register_training_params(training)
    start = time.time()
    training_loop(
        working_dir=str(run_dir),
        model=model,
        epoch_range=range(training["num_epochs"]),
        dataloaders=loaders,
        optimizer_mngr=OptimizerManager.build_from_config(config=training, model=model),
        metric="val_set/accuracy",
        maximize=True,
        best_metric=-1.0,
        num_epochs=training["num_epochs"],
        model_arch=model_config,
        training_config=training,
        dataset_config=data_config,
        seed=args.seed,
        device=device,
    )

    # Accuracy at each stage: how much do the push step and the pruning cost?
    final_dir = run_dir / "final"
    stages = {"best epoch": accuracies(load_proto(run_dir / "best", device), loaders, device),
              "after push and pruning": accuracies(model, loaders, device)}
    if args.arch == "protopnet":
        finetune_last_layer(model, loaders, training["final_finetuning"], device)
        torch.save(model.state_dict(), final_dir / "model_state.pth")
        stages["after last-layer fine-tuning"] = accuracies(model, loaders, device)
    minutes = (time.time() - start) / 60

    model = load_proto(final_dir, device)
    metrics = classification_metrics(*predict(lambda x: model(x)[0], loaders["test_set"], device))
    active = sum(model.prototype_is_active(p) for p in range(model.num_prototypes))
    out = results_dir(args.smoke)
    save_json({"model": TITLES[args.arch], "test": metrics, "stages": stages, "num_prototypes": active,
               "train_minutes": minutes, "run": provenance(config_record, args.seed, device)},
              out / f"{name}.json")
    if name == args.arch:
        plot_confusion_matrix(metrics["confusion_matrix"], f"{TITLES[args.arch]}, test set",
                              out / "figures" / f"{name}_confusion_matrix.png")
    print(stages)
    print({k: metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}, f"{active} prototypes")


if __name__ == "__main__":
    main()
