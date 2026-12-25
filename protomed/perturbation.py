"""CaBRNet's local perturbation analysis, for two ways of locating a prototype in an image.

Usage:  python -m protomed.perturbation
Writes: results/perturbation.json

For each test image and each prototype it looks like, CaBRNet damages the image in two ways:
  focus: mostly the pixels that the map declares important;
  dual:  mostly all the other pixels.
If the map is right, similarity should drop with "focus" and hardly move with "dual".
"""

import argparse
import subprocess
import sys

import pandas as pd

from protomed import ROOT
from protomed.utils import RESULTS, get_device, load_yaml, provenance, save_json

CONFIGS = ROOT / "configs" / "protopnet"
MAPS = {"Prototype similarity": "upsampling", "Prototype PRP": "prp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CaBRNet's perturbation benchmark and summarise it")
    parser.add_argument("--sampling-ratio", type=int, default=10, help="use one test image out of N")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    results = {}
    for title, name in MAPS.items():
        output = ROOT / "runs" / "protopnet" / f"benchmark_{name}"
        subprocess.run([
            sys.executable, "-m", "cabrnet.main", "benchmark", "--overwrite", "--device", device,
            "--checkpoint-dir", str(ROOT / "runs" / "protopnet" / "final"),
            "--visualization", str(CONFIGS / f"visualization_{name}.yml"),
            "--benchmark-configuration", str(CONFIGS / "cabrnet_benchmark.yml"),
            "--output-dir", str(output), "--sampling-ratio", str(args.sampling_ratio),
        ], cwd=ROOT, check=True, capture_output=True)
        table = pd.read_csv(output / "perturbation_analysis" / "local_perturbation_analysis.csv")
        for kind, column in (("focus", "score_after_perturbation"), ("dual", "dual_score_after_perturbation")):
            table[kind] = (table.original_score - table[column]) / table.original_score
        drops = table.groupby("perturbation")[["focus", "dual"]].mean()
        results[title] = {"n_images": int(table.img_id.nunique()), "mean_similarity_drop": drops.to_dict(orient="index")}
        print(title, drops.round(3), sep="\n")
    config = {"sampling_ratio": args.sampling_ratio, "benchmark": load_yaml(CONFIGS / "cabrnet_benchmark.yml")}
    save_json({"results": results, "run": provenance(config, 42, device)}, RESULTS / "perturbation.json")


if __name__ == "__main__":
    main()
