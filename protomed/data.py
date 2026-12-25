"""BloodMNIST: download, conversion to memory-mapped arrays, dataset class and dataloaders.

Usage:  python -m protomed.data            # download and prepare the 224x224 version (1.5 GB)
        python -m protomed.data --size 64  # smaller version, enough for smoke runs (156 MB)

Source: MedMNIST+ on Zenodo (record 10519652), CC BY 4.0. Original images: Acevedo et al., 2020.
"""

import argparse
import copy
import hashlib
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F
from cabrnet.core.utils.data import DatasetManager
from PIL import Image
from torch.utils.data import Dataset

from protomed import ROOT

DATA_DIR = ROOT / "data"
URL = "https://zenodo.org/records/10519652/files/bloodmnist{suffix}.npz?download=1"
# File suffix and MD5 for each image size, copied from medmnist/info.py (v3.0.2)
FILES = {
    28: ("", "7053d0359d879ad8a5505303e11de1dc"),
    64: ("_64", "2b94928a2ae4916078ca51e05b6b800b"),
    128: ("_128", "adace1e0ed228fccda1f39692059dd4c"),
    224: ("_224", "b718ff6835fcbdb22ba9eacccd7b2601"),
}
SPLITS = ("train", "val", "test")
CLASS_NAMES = (
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocyte",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
)


class BloodMNIST(Dataset):
    """One split of BloodMNIST, read from memory-mapped arrays.

    Follows the torchvision convention (``transform``, ``target_transform``) because CaBRNet builds its
    datasets by class name from a YAML file and expects that interface.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
    ) -> None:
        self.root = Path(root) if Path(root).is_absolute() else ROOT / root
        self.images_path = self.root / f"{split}_images.npy"
        if not self.images_path.exists():
            raise FileNotFoundError(f"{self.images_path} not found. Run `python -m protomed.data` first.")
        self.labels = np.load(self.root / f"{split}_labels.npy")
        self.transform = transform
        self.target_transform = target_transform
        self._images: np.ndarray | None = None

    @property
    def images(self) -> np.ndarray:
        # Opened on first use: only the pages that are read take memory
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        return self._images

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image: Any = Image.fromarray(np.asarray(self.images[index]))
        label = int(self.labels[index])
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return image, label


class GPULoader:
    """Dataloader that keeps a whole split in device memory as uint8 and prepares the batches there.

    Python worker processes were the bottleneck on the laptop used here (see DECISIONS.md). This class offers what
    CaBRNet and the training code need from a dataloader: iteration, ``len``, ``dataset`` and ``batch_size``.
    """

    def __init__(self, dataset: Dataset, images: torch.Tensor, labels: torch.Tensor, config: dict[str, Any]) -> None:
        self.dataset = dataset
        self.images, self.labels = images, labels
        self.batch_size = config["batch_size"]
        self.shuffle = config["shuffle"]
        self.drop_last = config.get("drop_last", False)
        self.augment = config.get("augment")
        transform = config["params"]["transform"]
        self.size = transform["resize"]["params"]["size"]
        self.mean, self.std = (
            torch.tensor(transform["normalize"]["params"][key], device=images.device).view(1, 3, 1, 1)
            for key in ("mean", "std")
        )

    def __len__(self) -> int:
        n = len(self.labels)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        n = len(self.labels)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        order = order.to(self.images.device)
        for i in range(len(self)):
            index = order[i * self.batch_size : (i + 1) * self.batch_size]
            x = self.images[index].permute(0, 3, 1, 2).float() / 255
            if list(x.shape[-2:]) != list(self.size):
                x = F.interpolate(x, size=self.size, mode="bilinear", antialias=True, align_corners=False)
            if self.augment:
                x = augment(x, **self.augment)
            yield (x - self.mean) / self.std, self.labels[index]


def augment(x: torch.Tensor, min_area: float, jitter: float) -> torch.Tensor:
    """Random crop-and-resize, horizontal and vertical flips, brightness / contrast / saturation, per image."""
    n, device = len(x), x.device

    def uniform(low: float, high: float) -> torch.Tensor:
        return torch.rand(n, device=device) * (high - low) + low

    # One affine transform per image: zoom into a random window, mirrored or not along each axis
    zoom = uniform(min_area, 1.0).sqrt()
    theta = torch.zeros(n, 2, 3, device=device)
    for axis in (0, 1):
        theta[:, axis, axis] = zoom * (torch.rand(n, device=device) < 0.5).float().mul(2).sub(1)
        theta[:, axis, 2] = uniform(-1, 1) * (1 - zoom)
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)

    brightness, contrast, saturation = (uniform(1 - jitter, 1 + jitter).view(-1, 1, 1, 1) for _ in range(3))
    x = x * brightness
    x = (x - x.mean(dim=(1, 2, 3), keepdim=True)) * contrast + x.mean(dim=(1, 2, 3), keepdim=True)
    grey = x.mean(dim=1, keepdim=True)
    return ((x - grey) * saturation + grey).clamp(0, 1)


def smoke_dataset_config(config: dict[str, Any], image_size: int = 64) -> dict[str, Any]:
    """Shrink a dataset configuration: small images and small batches."""
    config = copy.deepcopy(config)
    for split in config.values():
        split["batch_size"] = 8
        split["params"]["transform"]["resize"]["params"]["size"] = [image_size, image_size]
    return config


def sampling_ratio(config: dict[str, Any], smoke: bool) -> int:
    """Smoke runs keep one image out of ``ratio`` in every split (about 48 validation images)."""
    if not smoke:
        return 1
    params = config["val_set"]["params"]
    return max(1, len(BloodMNIST(params["root"], params["split"])) // 48)


def get_dataloaders(config: dict[str, Any], device: str, smoke: bool = False) -> dict[str, GPULoader]:
    """One loader per split. CaBRNet builds the datasets, so every model sees exactly the same images."""
    ratio = sampling_ratio(config, smoke)
    datasets = DatasetManager.get_datasets(config=config, sampling_ratio=ratio)
    cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # train_set and projection_set share their images
    loaders = {}
    for name, split_config in config.items():
        split = split_config["params"]["split"]
        if split not in cache:
            source = BloodMNIST(split_config["params"]["root"], split)
            chunks = range(0, len(source), 512 * ratio)
            images = [torch.tensor(source.images[i : i + 512 * ratio : ratio], device=device) for i in chunks]
            cache[split] = torch.cat(images), torch.tensor(source.labels[::ratio], device=device)
        loaders[name] = GPULoader(datasets[name]["dataset"], *cache[split], split_config)
    return loaders


def download(size: int = 224, data_dir: Path = DATA_DIR) -> Path:
    """Download one BloodMNIST file, check its MD5, and unpack it to .npy files."""
    suffix, md5 = FILES[size]
    archive = data_dir / "raw" / f"bloodmnist{suffix or '_28'}.npz"
    out_dir = data_dir / f"bloodmnist_{size}"
    if all((out_dir / f"{s}_{kind}.npy").exists() for s in SPLITS for kind in ("images", "labels")):
        print(f"Already prepared: {out_dir}")
        return out_dir

    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        url = URL.format(suffix=suffix)
        print(f"Downloading {url}")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(archive)

    print("Checking MD5")
    with open(archive, "rb") as f:
        found = hashlib.file_digest(f, "md5").hexdigest()
    if found != md5:
        raise RuntimeError(f"MD5 mismatch for {archive}: expected {md5}, got {found}. Delete it and retry.")

    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(archive) as npz:
        for split in SPLITS:
            np.save(out_dir / f"{split}_images.npy", npz[f"{split}_images"])
            np.save(out_dir / f"{split}_labels.npy", npz[f"{split}_labels"].squeeze(1).astype(np.int64))
            print(f"{split}: {len(npz[f'{split}_labels'])} images")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and prepare BloodMNIST")
    parser.add_argument("--size", type=int, choices=FILES, default=224)
    print(f"Ready: {download(parser.parse_args().size)}")
