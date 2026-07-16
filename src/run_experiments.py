"""
Run training experiments for AlexNetManifold model on THINGS dataset.
"""

import argparse, json, os
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from plot_results import plot_results
from train import train
import logging

logging.basicConfig(level=logging.INFO)

OUTPUT_DIR = "../output"
DATA_ROOT = "../THINGS-database"
THINGS_ROOT = "../THINGS-database/osfstorage/object_images"


def start_experiment(args):
    logging.info("=" * 60)
    logging.info(f"Config: pretrained={args.pretrained}  freeze={args.freeze_backbone}"
          f"latent_d={args.latent_d}  lr={args.lr}  epochs={args.n_epochs}")
    logging.info(f"manifest={args.manifest}")
    logging.info("=" * 60)

    tag = f"{'pt' if args.pretrained else 'scratch'}"
    tag += f"_{'frozen' if args.freeze_backbone else 'trainable'}"
    tag += f"_d{args.latent_d}"
    tag += f"_lam{args.lam:.2f}"
    exp_dir = os.path.join(OUTPUT_DIR, f"exp_v7_{tag}")
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(f"{exp_dir}/models", exist_ok=True)
    os.makedirs(f"{exp_dir}/plots",  exist_ok=True)

    logging.info("\nSTEP 1: Load data")
    all_df = pd.read_csv(args.manifest)

    if "concept" in all_df.columns and "category" not in all_df.columns:
        all_df = all_df.rename(columns={"concept": "category"})

    train_df = all_df[all_df["trial_type"] == "train"].copy()
    train_df = train_df.dropna(subset=["pointcloud_path", "img_path", "category"])

    logging.info(f"Columns: {list(train_df.columns)}")
    logging.info(f"Total rows: {len(train_df)}")
    logging.info(f"Unique concepts: {train_df['category'].nunique()}")
    counts = train_df["category"].value_counts()
    logging.info(f"Trials/concept — min:{counts.min()}  median:{counts.median():.0f}"
          f"max:{counts.max()}  (≥5 trials: {(counts>=5).sum()} concepts)")

    unique_cats = sorted(train_df["category"].dropna().unique())
    cat_to_idx = {c: i for i, c in enumerate(unique_cats)}
    n_classes = len(cat_to_idx)

    logging.info(f"\n After filtering: {len(train_df)} samples, {n_classes} classes")
    counts = train_df["category"].value_counts()
    logging.info(f"Samples per class — "
          f"min: {counts.min()}, median: {counts.median():.0f}, "
          f"max: {counts.max()}, classes with ≥5: {(counts >= 5).sum()}")

    logging.info("\nSTEP 2: Train and validation split of dataset: 80/20 stratified")
    try:
        tr_df, vl_df = train_test_split(
            train_df, test_size=0.2, stratify=train_df["category"],
            random_state=42
        )
    except ValueError:
        logging.warning("Stratify failed as some classes have 1 sample, using random split")
        tr_df, vl_df = train_test_split(train_df, test_size=0.2, random_state=42)

    logging.info(f"Train set: {len(tr_df)}, validation set: {len(vl_df)}")

    logging.info(f"\nSTEP 3: Train AlexNetManifold (v7, {tag})")
    model, history = train(
        tr_df, vl_df, cat_to_idx, n_classes,
        things_root=THINGS_ROOT,
        data_root=DATA_ROOT,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        latent_d=args.latent_d,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        lam=args.lam,
    )
    model_path = f"{exp_dir}/models/alexnet_manifold.pth"
    torch.save(model.state_dict(), model_path)
    history.to_csv(f"{exp_dir}/history.csv", index=False)
    logging.info(f"\nModel saved to {model_path}")

    with open(f"{exp_dir}/config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    plot_results(history, f"{exp_dir}/plots")

    best = history.loc[history["val_top1"].idxmax()]
    logging.info(f"\n{'='*60}")
    logging.info(f"BEST val_top1 = {best['val_top1']:.4f} "
          f"(top5={best['val_top5']:.4f}) at epoch {int(best['epoch'])}")
    logging.info(f"{'='*60}\n")
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLab experiments")
    parser.add_argument("--manifest", type=str,
                        default=os.path.join(OUTPUT_DIR, "manifest_all.csv"),
                        help="Path to manifest csv created by data_preprocess.py")
    parser.add_argument("--pretrained", action="store_true",
                        help="Use ImageNet-pretrained AlexNet weights")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze AlexNet conv + classifier layers")
    parser.add_argument("--latent-d", type=int, default=32,
                        help="Latent dimension for toporegularization target Z")

    parser.add_argument("--n-epochs",   type=int,   default=200)
    parser.add_argument("--batch-size", type=int,   default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lam", type=float, default=0.5, help="λ in loss = (1-λ)·CE + λ·topo")

    args = parser.parse_args()
    start_experiment(args)
    logging.info("Finished")
