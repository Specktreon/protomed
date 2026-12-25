"""Print the README tables from the files in results/, so that no number is copied by hand.

Usage:  python -m protomed.summarize
"""

import json

import numpy as np

from protomed.utils import RESULTS

NAMES = {
    "baseline": "ResNet-18 (baseline)",
    "protopnet": "ProtoPNet",
    "protopnet_reference": "ProtoPNet, reference loss weights",
    "prototree": "ProtoTree",
}
SEEDS = ("", "_seed43", "_seed44")  # "" is the main run, seed 42


def load(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def spread(values: list[float]) -> str:
    """Mean and standard deviation in %, over the seeds."""
    if len(values) < 2:
        return "one seed only"
    return f"{100 * np.mean(values):.2f} ± {100 * np.std(values, ddof=1):.2f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"] * len(header), *rows]) + "\n"


def classification() -> str:
    rows = []
    for name, title in NAMES.items():
        if not (main := load(name)):
            continue
        test = main["test"]
        low, high = test["accuracy_ci95"]
        seeds = [r["test"]["accuracy"] for s in SEEDS if (r := load(name + s))]
        rows.append([title, f"{test['accuracy']:.2%} ({100 * low:.2f} to {100 * high:.2f})",
                     f"{test['balanced_accuracy']:.2%}", f"{test['macro_f1']:.2%}", spread(seeds),
                     f"{main['train_minutes']:.0f} min"])
    return table(["Model", "Accuracy (95% interval)", "Balanced accuracy", "Macro-F1",
                  "Accuracy, mean ± std over 3 seeds (%)", "Training"], rows)


def prototypes() -> str:
    rows = []
    for name in ("protopnet_reference", "protopnet"):
        for seed in SEEDS:
            if not (stats := load(f"{name}{seed}_prototypes")):
                continue
            rows.append([NAMES[name], seed[5:] or "42", f"{stats['own_class_nearest']:.1%}",
                         f"{stats['mean_purity_top10']:.1%}", f"{stats['distinct_patches']} of {stats['num_prototypes']}",
                         str(stats["border_prototypes"]),
                         f"{stats['warning_signals']['protopnet_similarity']['auroc']:.2f}"])
    return table(["Model", "Seed", "Nearest prototype of the right class", "Purity", "Distinct patches",
                  "On the image border", "Error detection by similarity (AUROC)"], rows)


def faithfulness() -> str:
    def cell(score: dict) -> str:
        return f"{score['mean']:.3f} ({score['ci95'][0]:.3f} to {score['ci95'][1]:.3f})"

    if not (results := load("faithfulness")):
        return "not run\n"
    rows = [[model, method, cell(r["deletion_auc"]), cell(r["insertion_auc"]),
             "reference" if method.startswith("Centre") else cell(r["gain_over_centre"])]
            for model, methods in results["results"].items() for method, r in methods.items()]
    return table(["Model", "Map", "Deletion AUC (low is good)", "Insertion AUC (high is good)",
                  "Insertion minus deletion, compared with the centre control"], rows)


def faithfulness_seeds() -> str:
    """Insertion minus deletion, compared with the centre control, for each seed."""
    runs = [r["results"] for s in SEEDS if (r := load(f"faithfulness{s}"))]
    rows = [[model, method, *(f"{run[model][method]['gain_over_centre']['mean']:+.3f}" for run in runs)]
            for model in runs[0] for method in runs[0][model] if "control" not in method]
    return table(["Model", "Map", *(f"Seed {s[5:] or 42}" for s in SEEDS[: len(runs)])], rows)


def perturbation() -> str:
    if not (data := load("perturbation")):
        return "not run\n"
    drops = {title: r["mean_similarity_drop"] for title, r in data["results"].items()}
    names = list(next(iter(drops.values())))
    rows = [[name, *(f"{drops[title][name][kind]:.0%}" for title in drops for kind in ("focus", "dual"))]
            for name in names]
    return table(["Perturbation", *(f"{title}: {kind}" for title in drops
                                    for kind in ("important pixels", "other pixels"))], rows)


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    for title, section in (("Classification", classification), ("Prototypes", prototypes), ("Faithfulness", faithfulness),
                           ("Faithfulness, all seeds", faithfulness_seeds),
                           ("Perturbation", perturbation)):
        print(f"### {title}\n\n{section()}")
