"""Command-line interface for NeuroRestore AI."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurorestore.data.brats import build_brats_manifest
from neurorestore.data.image_folder import build_image_folder_manifest
from neurorestore.data.io import load_manifest
from neurorestore.data.synthetic import create_demo_dataset
from neurorestore.data.validation import validate_manifest
from neurorestore.utils.config import load_yaml, resolve_variant_config


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroRestore AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("generate-demo", help="Generate synthetic brain MRI dataset & manifest")
    p_demo.add_argument("--output-dir", default="data/raw/demo")
    p_demo.add_argument("--manifest", default="data/manifests/demo_manifest.csv")
    p_demo.add_argument("--num-subjects", type=int, default=12)
    p_demo.add_argument("--slices-per-subject", type=int, default=3)
    p_demo.add_argument("--size", type=int, default=128)
    p_demo.add_argument("--seed", type=int, default=42)

    p_val = sub.add_parser("validate", help="Validate a dataset manifest")
    p_val.add_argument("--manifest", required=True)

    p_train = sub.add_parser("train", help="Train a model configuration variant")
    p_train.add_argument("--manifest", default="data/manifests/demo_manifest.csv")
    p_train.add_argument("--data-config", default="configs/data.yaml")
    p_train.add_argument("--config", required=True, help="Model YAML config (e.g., configs/cnn.yaml)")
    p_train.add_argument("--variant", default="A", help="Variant key (A, B, or C)")

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved checkpoint on a split")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--manifest", default="data/manifests/demo_manifest.csv")
    p_eval.add_argument("--split", default="test", choices=["validation", "test"])
    p_eval.add_argument("--output-dir", default=None)

    p_brats = sub.add_parser("import-brats", help="Build a subject-split manifest from BraTS2020 NIfTI folders")
    p_brats.add_argument("--dataset-dir", required=True, help="Path to MICCAI_BraTS2020_TrainingData")
    p_brats.add_argument("--manifest", default="data/manifests/brats2020_manifest.csv")
    p_brats.add_argument("--modality", default="t1", choices=["t1", "t1ce", "t2", "flair"])
    p_brats.add_argument("--slice-start", type=int, default=22)
    p_brats.add_argument("--slice-count", type=int, default=100)
    p_brats.add_argument("--slice-step", type=int, default=10)
    p_brats.add_argument("--max-subjects", type=int, default=None)
    p_brats.add_argument("--seed", type=int, default=42)

    p_img = sub.add_parser("import-images", help="Build a manifest from 2D PNG/JPG MRI folders (e.g. Training/Testing)")
    p_img.add_argument("--dataset-dir", required=True, help="Root folder containing Training/ and Testing/ or class folders")
    p_img.add_argument("--manifest", default="data/manifests/kaggle_mri_2d_manifest.csv")
    p_img.add_argument("--max-per-class", type=int, default=None)
    p_img.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.command == "generate-demo":
        df = create_demo_dataset(
            output_dir=args.output_dir,
            manifest_path=args.manifest,
            num_subjects=args.num_subjects,
            slices_per_subject=args.slices_per_subject,
            image_size=args.size,
            seed=args.seed,
        )
        print(f"Created {len(df)} synthetic samples at {args.output_dir} -> {args.manifest}")

    elif args.command == "validate":
        df = load_manifest(args.manifest)
        report = validate_manifest(df)
        print(f"Total: {report.total_records} | Valid: {report.valid_count} | Failed: {report.failed_count}")
        for issue in report.issues:
            print(f"[{issue.severity.upper()}] {issue.sample_id}: {issue.issue}")

    elif args.command == "train":
        from neurorestore.training.train import run_training

        df = load_manifest(args.manifest)
        data_cfg = load_yaml(args.data_config)
        model_cfg = resolve_variant_config(args.config, variant=args.variant)
        res = run_training(manifest_df=df, model_config=model_cfg, data_config=data_cfg)
        print(f"Run '{res['run_id']}' finished. Best val loss: {res['best_val_loss']:.6f} @ epoch {res['best_epoch']}")
        print(f"Checkpoint: {res['checkpoint_path']}")

    elif args.command == "evaluate":
        from neurorestore.evaluation.evaluate import evaluate_checkpoint

        df = load_manifest(args.manifest)
        out_dir = args.output_dir or f"experiments/{Path(args.checkpoint).stem}"
        res = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            manifest_df=df,
            split=args.split,
            output_dir=out_dir,
        )
        print(f"Evaluation on '{args.split}' split complete. Aggregate metrics:")
        for k, v in res["aggregate"].items():
            print(f"  {k}: {v['mean']:.4f} +/- {v['ci95']:.4f} (std={v['std']:.4f})")

    elif args.command == "import-brats":
        df = build_brats_manifest(
            dataset_root=args.dataset_dir,
            manifest_path=args.manifest,
            modality=args.modality,
            slice_start=args.slice_start,
            slice_count=args.slice_count,
            slice_step=args.slice_step,
            max_subjects=args.max_subjects,
            seed=args.seed,
        )
        print(f"Indexed {len(df)} BraTS slices into {args.manifest}")

    elif args.command == "import-images":
        df = build_image_folder_manifest(
            dataset_root=args.dataset_dir,
            manifest_path=args.manifest,
            max_per_class=args.max_per_class,
            seed=args.seed,
        )
        print(f"Indexed {len(df)} 2D MRI images into {args.manifest}")


if __name__ == "__main__":
    main()
