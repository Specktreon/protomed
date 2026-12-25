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
from typing import Any, Callable

import numpy as np
from cabrnet.core.utils.data import DatasetManager
from PIL import Image
from torch.utils.data import DataLoader, Dataset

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
        # Opened on first use, so each dataloader worker maps the file itself
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        return self._images

    def __getstate__(self) -> dict[str, Any]:
        # Pickling a memmap would copy the whole array (1.8 GB) into every worker on Windows
        return {**self.__dict__, "_images": None}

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


def smoke_dataset_config(config: dict[str, Any], image_size: int = 64) -> dict[str, Any]:
    """Shrink a dataset configuration: small images, small batches, no worker processes."""
    config = copy.deepcopy(config)
    for split in config.values():
        split.update(batch_size=8, num_workers=0)
        for op in split["params"]["transform"].values():
            if "size" in op.get("params", {}):
                op["params"]["size"] = [image_size, image_size]
    return config


def sampling_ratio(config: dict[str, Any], smoke: bool) -> int:
    """Smoke runs keep one image out of ``ratio`` in every split (about 48 validation images)."""
    if not smoke:
        return 1
    params = config["val_set"]["params"]
    return max(1, len(BloodMNIST(params["root"], params["split"])) // 48)


def get_dataloaders(config: dict[str, Any], smoke: bool = False) -> dict[str, DataLoader]:
    """Build the dataloaders with CaBRNet, so that every model sees exactly the same data pipeline."""
    return DatasetManager.get_dataloaders(config=config, sampling_ratio=sampling_ratio(config, smoke))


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
