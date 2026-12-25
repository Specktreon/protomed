"""Short trainings that compare separation weights for ProtoPNet, on the validation set only.

Usage:  python -m protomed.screen_separation
Writes: results/screen_separation.json

With CaBRNet's reference weight (-0.08) the prototypes of different classes collapse onto each other on this dataset.
This script justifies the weight written in configs/protopnet/training.yml (see DECISIONS.md).
"""

import argparse
import copy
import time

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.utils.optimizers import OptimizerManager

from protomed import ROOT
from protomed.data import get_dataloaders
from protomed.prototypes import collect, prototype_statistics
from protomed.utils import RESULTS, get_device, load_yaml, provenance, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare separation weights on the validation set")
    parser.add_argument("--weights", type=float, nargs="+", default=[-0.08, -0.12, -0.16, -0.2, -0.3, -0.4, -0.8])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--joint", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device(args.device)
    loaders = get_dataloaders(load_yaml(ROOT / "configs" / "dataset.yml"), device)
    base = load_yaml(ROOT / "configs" / "protopnet" / "training.yml")
    rows = []
    for weight in args.weights:
        set_seed(args.seed)
        start = time.time()
        training = copy.deepcopy(base)
        training["num_epochs"] = args.warmup + args.joint
        training["periods"]["warmup"]["epoch_range"] = [0, args.warmup - 1]
        training["periods"]["main_training"]["epoch_range"] = [args.warmup, args.warmup + args.joint - 1]
        training["auxiliary_info"]["loss_coefficients"]["separability"] = weight
        model = CaBRNet.build_from_config(load_yaml(ROOT / "configs" / "protopnet" / "model_arch.yml"), seed=args.seed)
        model.register_training_params(training)
        manager = OptimizerManager.build_from_config(training, model)
        for epoch in range(training["num_epochs"]):
            manager.freeze(epoch)
            model._train_epoch(loaders, manager, device=device, epoch_idx=epoch)
            manager.scheduler_step(epoch, None)
        before = model.evaluate(loaders, "val_set", device=device)
        projection_info = model.project(loaders["projection_set"], device=device)
        labels, preds, scores, grid = collect(model, loaders["val_set"], device)
        stats = prototype_statistics(model, projection_info, labels, scores, grid)
        stats.pop("purity_top10")
        rows.append({
            "separation_weight": weight,
            "val_accuracy_before_push": before["val_set/accuracy"],
            "val_accuracy_after_push": float((labels == preds).mean()),
            "val_cluster_distance": before["val_set/clustering"],
            "val_separation_distance": before["val_set/separation"],
            **stats,
            "minutes": (time.time() - start) / 60,
        })
        print(rows[-1], flush=True)
        config = {"weights": args.weights, "warmup_epochs": args.warmup, "joint_epochs": args.joint}
        save_json({"rows": rows, "run": provenance(config, args.seed, device)}, RESULTS / "screen_separation.json")


if __name__ == "__main__":
    main()
