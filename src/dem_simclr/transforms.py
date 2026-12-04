"""Tensor-only augmentations for single-band DEM patches."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


class DEMAugmentation:
    """Create stochastic topology-preserving views of a DEM patch."""

    def __init__(self, config: dict) -> None:
        self.crop_scale_min = float(config.get("crop_scale_min", 0.7))
        self.horizontal_flip_probability = float(
            config.get("horizontal_flip_probability", 0.5)
        )
        self.vertical_flip_probability = float(config.get("vertical_flip_probability", 0.5))
        self.rotation_probability = float(config.get("rotation_probability", 0.75))
        self.noise_probability = float(config.get("noise_probability", 0.5))
        self.noise_standard_deviation = float(config.get("noise_standard_deviation", 0.005))
        if not 0.0 < self.crop_scale_min <= 1.0:
            raise ValueError("crop_scale_min must be in (0, 1]")

    @staticmethod
    def _event(probability: float) -> bool:
        return bool(torch.rand(()) < probability)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        output = tensor.clone()
        _, height, width = output.shape
        scale = float(torch.empty(()).uniform_(self.crop_scale_min, 1.0))
        crop_height = max(2, int(round(height * scale)))
        crop_width = max(2, int(round(width * scale)))
        top = int(torch.randint(0, height - crop_height + 1, ()).item())
        left = int(torch.randint(0, width - crop_width + 1, ()).item())
        output = output[:, top : top + crop_height, left : left + crop_width]
        output = functional.interpolate(
            output.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(0)
        if self._event(self.horizontal_flip_probability):
            output = torch.flip(output, dims=(2,))
        if self._event(self.vertical_flip_probability):
            output = torch.flip(output, dims=(1,))
        if self._event(self.rotation_probability):
            output = torch.rot90(output, int(torch.randint(0, 4, ()).item()), dims=(1, 2))
        if self._event(self.noise_probability) and self.noise_standard_deviation > 0:
            output = output + torch.randn_like(output) * self.noise_standard_deviation
        return output.clamp_(0.0, 1.0).contiguous()

