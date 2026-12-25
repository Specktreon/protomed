import torch

from protomed import ROOT
from protomed.data import BloodMNIST, augment, get_dataloaders, smoke_dataset_config
from protomed.utils import load_yaml


def make_config(data_root):
    config = smoke_dataset_config(load_yaml(ROOT / "configs" / "dataset.yml"))
    for split in config.values():
        split["params"]["root"] = str(data_root)
    return config


def test_dataset_returns_image_and_label(data_root):
    dataset = BloodMNIST(data_root, "train")
    image, label = dataset[0]
    assert len(dataset) == 48
    assert image.size == (64, 64) and image.mode == "RGB"
    assert 0 <= label < 8


def test_loader_matches_cabrnet_transforms(data_root):
    """The fast loader must give the same tensors as the transforms described in the CaBRNet config."""
    loader = get_dataloaders(make_config(data_root), "cpu")["test_set"]
    images, labels = next(iter(loader))
    expected = [loader.dataset[i] for i in range(len(images))]
    assert torch.allclose(images, torch.stack([x for x, _ in expected]), atol=1e-5)
    assert labels.tolist() == [y for _, y in expected]


def test_projection_set_keeps_the_order(data_root):
    """CaBRNet finds a prototype's source image from its position, so this loader must not shuffle or augment."""
    loader = get_dataloaders(make_config(data_root), "cpu")["projection_set"]
    labels = torch.cat([y for _, y in loader])
    assert labels.tolist() == BloodMNIST(data_root, "train").labels.tolist()


def test_augment_keeps_shape_and_range():
    x = torch.rand(4, 3, 32, 32)
    out = augment(x, min_area=0.8, jitter=0.1)
    assert out.shape == x.shape
    assert 0 <= out.min() and out.max() <= 1
    assert not torch.allclose(out, x)
