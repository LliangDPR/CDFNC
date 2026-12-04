"""Single-channel ResNet encoder and SimCLR projection model."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class DEMEncoder(nn.Module):
    """Adapt a torchvision ResNet to one-channel elevation patches."""

    def __init__(
        self,
        backbone: str = "resnet18",
        fine_grained_stem: bool = True,
        pretrained: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        constructors = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT, 512),
            "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT, 512),
            "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT, 2048),
        }
        if backbone not in constructors:
            raise ValueError(f"Unsupported backbone: {backbone}")
        constructor, default_weights, feature_dimension = constructors[backbone]
        network = constructor(weights=default_weights if pretrained else None)
        original_weight = network.conv1.weight.detach().clone()
        kernel_size = 3 if fine_grained_stem else 7
        padding = 1 if fine_grained_stem else 3
        network.conv1 = nn.Conv2d(1, 64, kernel_size, stride=2, padding=padding, bias=False)
        if pretrained:
            channel_mean = original_weight.mean(dim=1, keepdim=True)
            if fine_grained_stem:
                channel_mean = channel_mean[:, :, 2:5, 2:5]
            with torch.no_grad():
                network.conv1.weight.copy_(channel_mean)
        else:
            nn.init.kaiming_normal_(network.conv1.weight, mode="fan_out", nonlinearity="relu")
        network.fc = nn.Identity()
        self.network = network
        self.dropout = nn.Dropout(dropout)
        self.feature_dimension = feature_dimension

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.network(inputs))


class ProjectionHead(nn.Module):
    """Three-layer projection head used only by the contrastive objective."""

    def __init__(self, input_dimension: int, hidden_dimension: int, output_dimension: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dimension, hidden_dimension),
            nn.BatchNorm1d(hidden_dimension),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.BatchNorm1d(hidden_dimension),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dimension, output_dimension),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class DEMSimCLR(nn.Module):
    """Bundle the encoder and projection head for training and export."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.encoder = DEMEncoder(
            backbone=str(config.get("backbone", "resnet18")),
            fine_grained_stem=bool(config.get("fine_grained_stem", True)),
            pretrained=bool(config.get("pretrained", False)),
            dropout=float(config.get("dropout", 0.1)),
        )
        self.projection = ProjectionHead(
            input_dimension=self.encoder.feature_dimension,
            hidden_dimension=int(config.get("hidden_dimension", 512)),
            output_dimension=int(config.get("output_dimension", 128)),
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(inputs)
        projections = self.projection(features)
        return features, projections

