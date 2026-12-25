"""Demo: upload a blood cell image, see both predictions, the Grad-CAM map and the closest prototypes.

Usage:  python app.py            # then open http://127.0.0.1:7860
Needs the two trained models: `python -m protomed.train_baseline` and `python -m protomed.train_proto protopnet`.
"""

import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from cabrnet.core.utils.data import DatasetManager
from matplotlib.colors import to_rgb as hex_to_rgb
from PIL import Image, ImageOps

from protomed import ROOT
from protomed.data import CLASS_NAMES, DATA_DIR, BloodMNIST
from protomed.gradcam import grad_cam, overlay, split_resnet, to_rgb
from protomed.prototypes import BOX, PROTOPNET_DIR, PrototypeSources, explain
from protomed.train_baseline import CHECKPOINT, load_baseline
from protomed.train_proto import load_proto
from protomed.utils import get_device

TOP = 3  # prototypes shown
NOTE = """**Research demo, not a medical device.** The models only know the 8 cell types of BloodMNIST and always answer
with one of them, even for a photo of a cat. Use a stained blood smear image with a single cell in the centre."""


class Demo:
    def __init__(self, checkpoint: Path = CHECKPOINT, directory: Path = PROTOPNET_DIR, device: str = "auto") -> None:
        self.device = get_device(device)
        self.baseline = load_baseline(self.device, checkpoint)
        self.protopnet = load_proto(directory, self.device)
        self.sources = PrototypeSources(directory)
        self.preprocess = DatasetManager.get_dataset_transform(str(directory / "dataset.yml"), "test_set")

    def __call__(self, image: Image.Image | None):
        if image is None:
            raise gr.Error("Please upload an image first.")
        image = image.convert("RGB")
        side = min(image.size)
        x = self.preprocess(ImageOps.fit(image, (side, side)))[None].to(self.device)
        shown = to_rgb(x[0])

        with torch.no_grad():
            cnn_logits = self.baseline(x)[0]
        cam = grad_cam(*split_resnet(self.baseline), x, cnn_logits.argmax()[None])[0].cpu().numpy()

        proto_logits, matches = explain(self.protopnet, x, k=TOP)
        panels = []  # one image and one caption per prototype
        for match in matches:
            grid = match.similarity_map.shape[0]
            heat = F.interpolate(torch.tensor(match.similarity_map)[None, None], size=shown.shape[:2],
                                 mode="bilinear", align_corners=False)[0, 0].numpy()
            this = draw_box(overlay(shown, heat), match.location, grid)
            that = draw_box(self.sources.image(match.proto_idx), self.sources.location(match.proto_idx), grid)
            panels.append(to_uint8(np.hstack([this, np.ones((this.shape[0], 8, 3)), that])))
            copies = f", shared by {match.copies} prototypes" if match.copies > 1 else ""
            panels.append(f"Your image (left) looks like **prototype {match.proto_idx}**, a training "
                          f"{CLASS_NAMES[match.class_idx]} (right{copies}). Similarity {match.similarity:.2f} "
                          f"(maximum 9.21), adds {match.contribution:.2f} to the score.")
        panels += [None, ""] * (TOP - len(matches))  # pruning can leave fewer prototypes than TOP
        return scores(cnn_logits), to_uint8(overlay(shown, cam)), scores(proto_logits), *panels


def scores(logits: torch.Tensor) -> dict[str, float]:
    return dict(zip(CLASS_NAMES, logits.softmax(dim=0).tolist()))


def to_uint8(image: np.ndarray) -> np.ndarray:
    return (image.clip(0, 1) * 255).astype(np.uint8)


def draw_box(image: np.ndarray, location: tuple[int, int], grid: int, width: int = 3) -> np.ndarray:
    """Outline one cell of the feature map directly in the pixels."""
    image, cell = image.copy(), image.shape[0] // grid
    top, left = location[0] * cell, location[1] * cell
    window = image[top : top + cell, left : left + cell]
    inside = window[width:-width, width:-width].copy()
    window[:] = hex_to_rgb(BOX)
    window[width:-width, width:-width] = inside
    return image


def example_images() -> list[str]:
    """One test image per class, exported from the local copy of the dataset (images are not in the repository)."""
    folder = ROOT / "runs" / "demo_examples"
    if not (DATA_DIR / "bloodmnist_224" / "test_images.npy").exists():
        return []
    folder.mkdir(parents=True, exist_ok=True)
    dataset = BloodMNIST(DATA_DIR / "bloodmnist_224", "test")
    paths = []
    for c, name in enumerate(CLASS_NAMES):
        path = folder / f"{name.replace(' ', '_')}.png"
        if not path.exists():
            dataset[int(np.flatnonzero(dataset.labels == c)[0])][0].save(path)
        paths.append(str(path))
    return paths


def build_interface(demo: Demo) -> gr.Blocks:
    with gr.Blocks(title="ProtoMed") as interface:
        gr.Markdown("# ProtoMed\nTwo ways to explain a blood cell classifier: Grad-CAM shows **where** a standard CNN "
                    "looked, ProtoPNet shows **which training examples** the cell looks like.\n\n" + NOTE)
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Blood cell image", height=300)
                button = gr.Button("Classify and explain", variant="primary")
                gr.Examples(example_images(), inputs=image, label="Test images, one per class")
            with gr.Column(scale=1):
                cnn_label = gr.Label(num_top_classes=3, label="Standard CNN (ResNet-18)")
                cam = gr.Image(label="Grad-CAM (yellow = strong evidence)", height=300)
            with gr.Column(scale=2):
                proto_label = gr.Label(num_top_classes=3, label="ProtoPNet")
                gr.Markdown(f"**This looks like that:** the {TOP} prototypes that add most to the score. The box marks "
                            "the matched position in each image.")
                panels = []
                for _ in range(TOP):
                    panels += [gr.Image(show_label=False, height=210), gr.Markdown()]
        button.click(demo, inputs=image, outputs=[cnn_label, cam, proto_label, *panels])
    return interface


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ProtoMed demo")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_interface(Demo(device=args.device)).launch(server_name="127.0.0.1", server_port=args.port)
