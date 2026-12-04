"""Feature extraction, similarity calculation, and retrieval metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import DEMFeatureDataset, load_archive
from .model import DEMSimCLR


def extract_features(
    config: dict,
    data_path: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Extract normalized backbone features in original archive order."""
    archive = load_archive(data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DEMSimCLR(config["model"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    dataset = DEMFeatureDataset(archive["patches"])
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"].get("batch_size", 64)),
        shuffle=False,
        num_workers=int(config["training"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    rows: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, _ in tqdm(loader, desc="extract", leave=False):
            features = model.encoder(inputs.to(device, non_blocking=True))
            rows.append(functional.normalize(features, dim=1).cpu().numpy())
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=np.concatenate(rows).astype(np.float32),
        region_labels=archive["region_labels"],
        locations=archive["locations"],
        source_names=archive["source_names"],
    )
    return output


def compute_similarity(features_path: str | Path, output_path: str | Path) -> Path:
    """Compute an all-pairs cosine similarity matrix from normalized features."""
    with np.load(features_path, allow_pickle=False) as archive:
        features = np.asarray(archive["features"], dtype=np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    normalized = features / np.maximum(norms, 1e-12)
    similarity = normalized @ normalized.T
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, similarity.astype(np.float32))
    return output


def cross_region_alignment_rate(
    similarity: np.ndarray,
    labels: np.ndarray,
    top_k: int = 10,
    threshold: float = 0.85,
) -> float:
    """Return the fraction of queries with a thresholded cross-region hit at K."""
    similarity = np.asarray(similarity)
    labels = np.asarray(labels)
    if similarity.shape != (len(labels), len(labels)):
        raise ValueError("Similarity matrix and label count do not match")
    if len(labels) < 2:
        raise ValueError("At least two samples are required")
    k = min(max(1, int(top_k)), len(labels) - 1)
    hits = 0
    for index in range(len(labels)):
        scores = similarity[index].copy()
        scores[index] = -np.inf
        candidates = np.argpartition(scores, -k)[-k:]
        cross_region = labels[candidates] != labels[index]
        if np.any(cross_region & (scores[candidates] >= threshold)):
            hits += 1
    return hits / len(labels)

