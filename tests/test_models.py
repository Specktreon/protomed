import copy

import pytest
import torch
from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.utils.optimizers import OptimizerManager
from captum.attr import LayerGradCam

from protomed import ROOT
from protomed.gradcam import grad_cam, split_protopnet, split_resnet
from protomed.prototypes import evidence_map, explain
from protomed.train_baseline import build_baseline
from protomed.train_proto import finetune_last_layer
from protomed.utils import load_yaml


def make_proto(arch):
    config = load_yaml(ROOT / "configs" / arch / "model_arch.yml")
    config["extractor"]["backbone"]["weights"] = "None"
    return CaBRNet.build_from_config(config).eval()


@pytest.fixture(scope="module")
def protopnet():
    torch.manual_seed(0)
    return make_proto("protopnet")


@pytest.fixture
def batch():
    torch.manual_seed(1)
    return torch.randn(2, 3, 64, 64)


def test_baseline_forward(batch):
    assert build_baseline().eval()(batch).shape == (2, 8)


@pytest.mark.parametrize("arch", ["protopnet", "prototree"])
def test_prototype_model_forward(arch, batch):
    assert make_proto(arch)(batch)[0].shape == (2, 8)


def test_grad_cam_matches_captum(batch):
    model = build_baseline().eval()
    target = torch.tensor([3, 5])
    ours = grad_cam(*split_resnet(model), batch, target)
    captum = LayerGradCam(model, model.layer4).attribute(batch, target, relu_attributions=True)
    captum = torch.nn.functional.interpolate(captum, size=(64, 64), mode="bilinear", align_corners=False)[:, 0]
    assert torch.allclose(ours, captum.detach(), atol=1e-6)


def test_split_protopnet_gives_the_same_logits(protopnet, batch):
    features, head = split_protopnet(protopnet)
    assert torch.allclose(head(features(batch)), protopnet(batch)[0], atol=1e-5)


def test_explanation_adds_up_to_the_prediction(protopnet, batch):
    """The class score is exactly the sum of prototype contributions: the explanation IS the computation."""
    logits, matches = explain(protopnet, batch[:1], k=10)
    assert torch.allclose(logits, protopnet(batch[:1])[0][0], atol=1e-4)
    target = matches[0].class_idx
    weights, class_map = protopnet.classifier.last_layer.weight, protopnet.classifier.proto_class_map
    scores = protopnet.similarities(batch[:1])[0].flatten(1).max(dim=1).values
    others = (weights[target] * scores * (1 - class_map[:, target])).sum()
    assert sum(m.contribution for m in matches) + others.item() == pytest.approx(logits[target].item(), abs=1e-3)


def test_evidence_map_shape(protopnet, batch):
    assert evidence_map(protopnet, batch, torch.tensor([0, 1])).shape == (2, 64, 64)


def test_last_layer_is_really_finetuned_after_pruning():
    """CaBRNet 1.2 fine-tunes a stale last layer after pruning, `finetune_last_layer` trains the real one.

    If the first assertion ever fails, CaBRNet fixed the problem and our workaround can be removed.
    """
    torch.manual_seed(0)
    model = make_proto("protopnet")
    training = load_yaml(ROOT / "configs" / "protopnet" / "training.yml")
    manager = OptimizerManager.build_from_config(copy.deepcopy(training), model)
    data = torch.utils.data.TensorDataset(torch.randn(16, 3, 64, 64), torch.arange(16) % 8)
    loader = torch.utils.data.DataLoader(data, batch_size=8)
    loaders = {name: loader for name in ("train_set", "projection_set", "test_set")}

    def epilogue(epochs):
        model.epilogue(loaders, manager, "", device="cpu", num_nearest_patches=6, pruning_threshold=0,
                       num_fine_tuning_epochs=epochs)
        return model.classifier.last_layer.weight.detach().clone()

    before = epilogue(epochs=0)
    assert torch.equal(epilogue(epochs=2), before)
    finetune_last_layer(model, loaders, {"num_epochs": 1, "lr": 1e-3}, "cpu")
    assert not torch.equal(model.classifier.last_layer.weight.detach(), before)
