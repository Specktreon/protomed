"""ProtoMed: interpretable medical image classification with prototype-based models."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Keep downloaded ImageNet weights inside the project, and allow deterministic CUDA matrix products.
# Both must be set before torch is imported.
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
