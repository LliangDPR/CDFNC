"""Cross-region contrastive objective and anti-collapse penalties."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def cross_region_nt_xent(
    first: torch.Tensor,
    second: torch.Tensor,
    labels: torch.Tensor | None,
    temperature: float,
    false_negative_similarity_threshold: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute stable NT-Xent with optional cross-region false-negative filtering."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("The two projection batches must have the same [B, D] shape")
    if first.shape[0] < 2:
        raise ValueError("NT-Xent requires at least two samples per batch")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    batch_size = first.shape[0]
    representations = functional.normalize(torch.cat((first, second), dim=0), dim=1)
    cosine = representations @ representations.T
    logits = cosine / temperature
    total = 2 * batch_size
    positive_index = (torch.arange(total, device=logits.device) + batch_size) % total

    valid = ~torch.eye(total, dtype=torch.bool, device=logits.device)
    if labels is not None:
        labels = labels.to(logits.device).reshape(-1)
        if len(labels) != batch_size:
            raise ValueError("labels must contain one region id per input sample")
        extended = torch.cat((labels, labels))
        cross_region = extended[:, None] != extended[None, :]
        likely_false_negative = cross_region & (cosine > false_negative_similarity_threshold)
        valid &= ~likely_false_negative
        valid[torch.arange(total, device=logits.device), positive_index] = True

    denominator_logits = logits.masked_fill(~valid, -torch.inf)
    log_denominator = torch.logsumexp(denominator_logits, dim=1)
    positive_logits = logits[torch.arange(total, device=logits.device), positive_index]
    loss = (log_denominator - positive_logits).mean()

    positive_mask = torch.zeros_like(valid)
    positive_mask[torch.arange(total, device=logits.device), positive_index] = True
    negative_mask = valid & ~positive_mask
    mean_negative = cosine[negative_mask].mean() if negative_mask.any() else cosine.new_tensor(0.0)
    metrics = {
        "contrastive_loss": loss.detach(),
        "positive_similarity": cosine[positive_mask].mean().detach(),
        "negative_similarity": mean_negative.detach(),
    }
    return loss, metrics


def anti_collapse_penalty(
    first: torch.Tensor,
    second: torch.Tensor,
    target_standard_deviation: float,
    standard_deviation_weight: float,
    covariance_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalize low per-dimension variance and off-diagonal covariance."""
    combined = torch.cat((first, second), dim=0)
    centered = combined - combined.mean(dim=0)
    standard_deviation = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
    standard_deviation_loss = functional.relu(
        target_standard_deviation - standard_deviation
    ).mean()
    denominator = max(1, combined.shape[0] - 1)
    covariance = centered.T @ centered / denominator
    off_diagonal = covariance - torch.diag(torch.diagonal(covariance))
    covariance_loss = off_diagonal.square().sum() / combined.shape[1]
    penalty = (
        standard_deviation_weight * standard_deviation_loss
        + covariance_weight * covariance_loss
    )
    metrics = {
        "std_loss": standard_deviation_loss.detach(),
        "covariance_loss": covariance_loss.detach(),
        "mean_feature_std": standard_deviation.mean().detach(),
    }
    return penalty, metrics

