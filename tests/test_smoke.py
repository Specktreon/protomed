"""End-to-end: run every script in --smoke mode on the synthetic dataset, on CPU."""

import json
import subprocess
import sys

import pytest

from protomed import ROOT
from protomed.data import CLASS_NAMES, BloodMNIST

RESULTS = ROOT / "runs" / "smoke" / "results"
COMMANDS = [  # (command, files it must write), in the order of the pipeline
    (["protomed.train_baseline"], ["baseline.json", "figures/baseline_confusion_matrix.png"]),
    (["protomed.gradcam"], ["figures/gradcam_correct_and_wrong.jpg"]),
    (["protomed.train_proto", "protopnet"], ["protopnet.json", "figures/protopnet_confusion_matrix.png"]),
    (["protomed.train_proto", "prototree"], ["prototree.json", "figures/prototree_confusion_matrix.png"]),
    (["protomed.prototypes"], ["protopnet_prototypes.json", "figures/protopnet_all_prototypes.jpg"]),
    (["protomed.faithfulness"], ["faithfulness.json", "figures/faithfulness_curves.png"]),
]


@pytest.mark.parametrize("command, outputs", COMMANDS, ids=[" ".join(c) for c, _ in COMMANDS])
def test_smoke_pipeline(command, outputs, data_root):
    for name in outputs:
        (RESULTS / name).unlink(missing_ok=True)
    args = [sys.executable, "-m", *command, "--smoke", "--device", "cpu"]
    if command[0] not in ("protomed.prototypes", "protomed.faithfulness"):  # these reuse the training config
        args += ["--data-root", str(data_root)]
    run = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    for name in outputs:
        assert (RESULTS / name).exists()
        if name.endswith(".json"):
            json.loads((RESULTS / name).read_text())


def test_demo_answers(data_root):
    """Uses the models trained by the smoke runs above."""
    from app import TOP, Demo

    smoke = ROOT / "runs" / "smoke"
    demo = Demo(smoke / "baseline" / "model.pth", smoke / "protopnet" / "final", "cpu")
    image, _ = BloodMNIST(data_root, "test")[0]
    cnn, cam, proto, *panels = demo(image)
    assert set(cnn) == set(proto) == set(CLASS_NAMES)
    assert sum(cnn.values()) == pytest.approx(1, abs=1e-4)
    assert cam.shape == (64, 64, 3)
    assert len(panels) == 2 * TOP
