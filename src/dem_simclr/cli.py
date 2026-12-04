"""Command-line interface for the complete DEM-SimCLR workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import load_config
from .data import load_archive, prepare_archive
from .inference import compute_similarity, cross_region_alignment_rate, extract_features
from .synthetic import make_demo_archive
from .training import train


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dem-simclr",
        description="Contrastive representation learning for digital elevation models",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Extract patches from DEM files")
    prepare.add_argument("--input", nargs="+", required=True, help="DEM files or directories")
    prepare.add_argument("--config", required=True, help="YAML configuration")
    prepare.add_argument("--output", required=True, help="Output .npz patch archive")

    demo = subparsers.add_parser("make-demo", help="Create a synthetic patch archive")
    demo.add_argument("--output", required=True, help="Output .npz patch archive")
    demo.add_argument("--samples-per-region", type=int, default=8)
    demo.add_argument("--size", type=int, default=32)
    demo.add_argument("--seed", type=int, default=42)

    training = subparsers.add_parser("train", help="Train a DEM-SimCLR model")
    training.add_argument("--config", required=True, help="YAML configuration")
    training.add_argument("--data", required=True, help="Input patch archive")
    training.add_argument("--output", required=True, help="Experiment output directory")

    extraction = subparsers.add_parser("extract", help="Extract normalized encoder features")
    extraction.add_argument("--config", required=True, help="YAML configuration")
    extraction.add_argument("--data", required=True, help="Input patch archive")
    extraction.add_argument("--checkpoint", required=True, help="Trained checkpoint")
    extraction.add_argument("--output", required=True, help="Output .npz feature archive")

    similarity = subparsers.add_parser("similarity", help="Compute cosine similarity")
    similarity.add_argument("--features", required=True, help="Input feature archive")
    similarity.add_argument("--output", required=True, help="Output .npy matrix")

    evaluation = subparsers.add_parser("evaluate", help="Compute cross-region alignment rate")
    evaluation.add_argument("--data", required=True, help="Input patch archive")
    evaluation.add_argument("--similarity", required=True, help="Input .npy matrix")
    evaluation.add_argument("--top-k", type=int, default=10)
    evaluation.add_argument("--threshold", type=float, default=0.85)
    return parser


def main(arguments: list[str] | None = None) -> None:
    """Dispatch one command and print its principal result."""
    args = _parser().parse_args(arguments)
    if args.command == "prepare":
        config = load_config(args.config)
        result = prepare_archive(args.input, args.output, config["data"])
        print(f"Patch archive: {result}")
    elif args.command == "make-demo":
        result = make_demo_archive(
            args.output,
            samples_per_region=args.samples_per_region,
            size=args.size,
            seed=args.seed,
        )
        print(f"Synthetic patch archive: {result}")
    elif args.command == "train":
        result = train(load_config(args.config), args.data, args.output)
        print(f"Best checkpoint: {result}")
    elif args.command == "extract":
        result = extract_features(
            load_config(args.config), args.data, args.checkpoint, args.output
        )
        print(f"Feature archive: {result}")
    elif args.command == "similarity":
        result = compute_similarity(args.features, args.output)
        print(f"Similarity matrix: {result}")
    elif args.command == "evaluate":
        archive = load_archive(args.data)
        similarity = np.load(Path(args.similarity), allow_pickle=False)
        rate = cross_region_alignment_rate(
            similarity,
            archive["region_labels"],
            top_k=args.top_k,
            threshold=args.threshold,
        )
        print(f"Cross-region alignment rate @{args.top_k}: {rate:.2%}")


if __name__ == "__main__":
    main()

