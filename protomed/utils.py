"""Small helpers shared by every script: seeds, configs, and result files that record how they were made."""

import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from loguru import logger

from protomed import ROOT

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


# CaBRNet logs through loguru: hide its debug messages and keep one short line per event
logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} {level} {message}")


def set_seed(seed: int) -> None:
    """Seed every random generator and ask PyTorch for deterministic operations (same as CaBRNet's CLI)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def get_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return name


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def provenance(config: Any, seed: int, device: str) -> dict[str, Any]:
    """Everything needed to trace a number back to the run that produced it."""
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return {
        "command": " ".join(["python", "-m", _module_name(), *sys.argv[1:]]),
        "config": config,
        "seed": seed,
        "device": torch.cuda.get_device_name(0) if "cuda" in device else (platform.processor() or "cpu"),
        "git_commit": git.stdout.strip() or None,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {name: version(name) for name in ("torch", "torchvision", "cabrnet", "scikit-learn")},
    }


def _module_name() -> str:
    path = Path(sys.argv[0])
    return f"protomed.{path.stem}" if path.parent.name == "protomed" else path.stem


def save_json(content: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def results_dir(smoke: bool) -> Path:
    """Smoke runs write to runs/smoke/results, so they can never overwrite a real result."""
    path = ROOT / "runs" / "smoke" / "results" if smoke else RESULTS
    (path / "figures").mkdir(parents=True, exist_ok=True)
    return path
