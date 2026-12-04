"""Reproducible PyTorch training loop."""

from __future__ import annotations

import csv
import json
import platform
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from .config import save_config
from .data import DEMContrastiveDataset, encode_labels, load_archive, stratified_split
from .losses import anti_collapse_penalty, cross_region_nt_xent
from .model import DEMSimCLR
from .transforms import DEMAugmentation


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch and select deterministic cuDNN behavior."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _environment() -> dict[str, str | bool | None]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _make_loaders(
    archive: dict[str, np.ndarray],
    config: dict,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    label_ids: np.ndarray,
) -> tuple[DataLoader, DataLoader]:
    training_config = config["training"]
    augmentation = DEMAugmentation(config["data"].get("augmentation", {}))
    train_dataset = DEMContrastiveDataset(
        archive["patches"], label_ids, train_indices, augmentation
    )
    validation_dataset = DEMContrastiveDataset(
        archive["patches"], label_ids, validation_indices, augmentation
    )
    batch_size = int(training_config["batch_size"])
    if batch_size < 2:
        raise ValueError("training.batch_size must be at least two")
    workers = int(training_config.get("num_workers", 0))

    sampler = None
    shuffle = True
    if bool(training_config.get("balance_regions", True)):
        train_labels = label_ids[train_indices]
        counts = Counter(int(label) for label in train_labels)
        class_weights = {label: 1.0 / count for label, count in counts.items()}
        weights = torch.as_tensor(
            [class_weights[int(label)] for label in train_labels], dtype=torch.double
        )
        generator = torch.Generator().manual_seed(int(config.get("seed", 42)))
        sampler = WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True, generator=generator
        )
        shuffle = False

    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=shuffle,
        sampler=sampler,
        drop_last=len(train_dataset) % batch_size == 1,
        **common,
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **common)
    return train_loader, validation_loader


def _batch_objective(
    model: DEMSimCLR,
    first: torch.Tensor,
    second: torch.Tensor,
    labels: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, dict[str, float]]:
    _, first_projection = model(first)
    _, second_projection = model(second)
    model_config = config["model"]
    training_config = config["training"]
    contrastive, contrastive_metrics = cross_region_nt_xent(
        first_projection,
        second_projection,
        labels=labels,
        temperature=float(model_config["temperature"]),
        false_negative_similarity_threshold=float(
            model_config.get("false_negative_similarity_threshold", 0.65)
        ),
    )
    regularization, regularization_metrics = anti_collapse_penalty(
        first_projection,
        second_projection,
        target_standard_deviation=float(training_config.get("target_feature_std", 0.5)),
        standard_deviation_weight=float(training_config.get("feature_std_weight", 0.02)),
        covariance_weight=float(training_config.get("covariance_weight", 0.001)),
    )
    total = contrastive + regularization
    tensors = {**contrastive_metrics, **regularization_metrics}
    metrics = {name: float(value.cpu()) for name, value in tensors.items()}
    metrics["loss"] = float(total.detach().cpu())
    return total, metrics


def _run_epoch(
    model: DEMSimCLR,
    loader: DataLoader,
    config: dict,
    device: torch.device,
    optimizer: AdamW | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    sample_count = 0
    progress = tqdm(loader, leave=False, desc="train" if training else "validate")
    for first, second, labels, _ in progress:
        first = first.to(device, non_blocking=True)
        second = second.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if len(first) < 2:
            continue
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss, metrics = _batch_objective(model, first, second, labels, config)
            if training:
                loss.backward()
                clip_grad_norm_(
                    model.parameters(),
                    float(config["training"].get("gradient_clip_norm", 1.0)),
                )
                optimizer.step()
        batch_count = len(first)
        sample_count += batch_count
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value * batch_count
        progress.set_postfix(loss=f"{metrics['loss']:.4f}")
    if sample_count == 0:
        raise ValueError("No complete batch with at least two samples was available")
    return {name: value / sample_count for name, value in totals.items()}


def _save_checkpoint(
    path: Path,
    model: DEMSimCLR,
    optimizer: AdamW,
    epoch: int,
    validation_loss: float,
    config: dict,
    label_names: list[str],
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "validation_loss": validation_loss,
            "config": config,
            "label_names": label_names,
        },
        path,
    )


def train(config: dict, data_path: str | Path, output_dir: str | Path) -> Path:
    """Train DEM-SimCLR and return the best checkpoint path."""
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    archive = load_archive(data_path)
    label_ids, label_names = encode_labels(archive["region_labels"])
    train_indices, validation_indices = stratified_split(
        label_ids,
        float(config["training"].get("validation_fraction", 0.2)),
        seed,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_config(config, output / "config.yaml")
    np.savez(
        output / "split_indices.npz",
        train_indices=train_indices,
        validation_indices=validation_indices,
    )
    with (output / "environment.json").open("w", encoding="utf-8") as handle:
        json.dump(_environment(), handle, indent=2)

    train_loader, validation_loader = _make_loaders(
        archive, config, train_indices, validation_indices, label_ids
    )
    device = _device()
    model = DEMSimCLR(config["model"]).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 1e-4)),
    )
    epochs = int(config["training"]["epochs"])
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    best_loss = float("inf")
    best_path = output / "best.pt"
    metrics_path = output / "metrics.csv"
    fieldnames = [
        "epoch",
        "learning_rate",
        "train_loss",
        "validation_loss",
        "train_positive_similarity",
        "validation_positive_similarity",
        "train_negative_similarity",
        "validation_negative_similarity",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            training_metrics = _run_epoch(model, train_loader, config, device, optimizer)
            validation_metrics = _run_epoch(model, validation_loader, config, device, None)
            row = {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": training_metrics["loss"],
                "validation_loss": validation_metrics["loss"],
                "train_positive_similarity": training_metrics["positive_similarity"],
                "validation_positive_similarity": validation_metrics["positive_similarity"],
                "train_negative_similarity": training_metrics["negative_similarity"],
                "validation_negative_similarity": validation_metrics["negative_similarity"],
            }
            writer.writerow(row)
            handle.flush()
            _save_checkpoint(
                output / "last.pt",
                model,
                optimizer,
                epoch,
                validation_metrics["loss"],
                config,
                label_names,
            )
            if validation_metrics["loss"] < best_loss:
                best_loss = validation_metrics["loss"]
                _save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    epoch,
                    best_loss,
                    config,
                    label_names,
                )
            scheduler.step()
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"train={training_metrics['loss']:.4f} | "
                f"validation={validation_metrics['loss']:.4f}"
            )
    return best_path

