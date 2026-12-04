"""Fast unit tests for the public method implementation."""

import torch

from dem_simclr.losses import anti_collapse_penalty, cross_region_nt_xent
from dem_simclr.model import DEMSimCLR


def test_model_shapes() -> None:
    config = {
        "backbone": "resnet18",
        "fine_grained_stem": True,
        "pretrained": False,
        "hidden_dimension": 32,
        "output_dimension": 16,
        "dropout": 0.0,
    }
    model = DEMSimCLR(config)
    features, projections = model(torch.rand(4, 1, 32, 32))
    assert features.shape == (4, 512)
    assert projections.shape == (4, 16)


def test_loss_is_finite_with_and_without_region_labels() -> None:
    first = torch.randn(4, 16, requires_grad=True)
    second = torch.randn(4, 16, requires_grad=True)
    for labels in (None, torch.tensor([0, 0, 1, 1])):
        loss, metrics = cross_region_nt_xent(
            first,
            second,
            labels=labels,
            temperature=0.1,
            false_negative_similarity_threshold=0.8,
        )
        assert torch.isfinite(loss)
        assert set(metrics) == {
            "contrastive_loss",
            "positive_similarity",
            "negative_similarity",
        }
    penalty, metrics = anti_collapse_penalty(first, second, 0.5, 0.02, 0.001)
    assert torch.isfinite(penalty)
    assert torch.isfinite(metrics["mean_feature_std"])

