"""
Plot training history: loss curves, accuracy curves.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging, os

logging.basicConfig(level=logging.INFO)


def plot_results(history, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    h = history

    plt.figure(figsize=(8, 5))
    for col in ["ae", "topo", "geom", "ce"]:
        if col in h.columns and h[col].abs().sum() > 0:
            plt.plot(h["epoch"], h[col], label=col)
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Training Loss Components")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"{plot_dir}/loss_curves.png"); plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(h["epoch"], h["train_top1"], label="train top-1")
    plt.plot(h["epoch"], h["val_top1"],   label="val top-1")
    if "val_top5" in h.columns:
        plt.plot(h["epoch"], h["val_top5"], label="val top-5", linestyle="--")
    plt.xlabel("epoch"); plt.ylabel("accuracy")
    plt.title("Classification Accuracy"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{plot_dir}/accuracy_curves.png"); plt.close()

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(h["epoch"], h["val_ce"], "b-", label="val CE loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("CE loss", color="b")
    ax2 = ax1.twinx()
    ax2.plot(h["epoch"], h["val_top1"], "r--", label="val top-1")
    ax2.set_ylabel("accuracy", color="r")
    fig.tight_layout()
    plt.savefig(f"{plot_dir}/combined_metrics.png"); plt.close()

    plt.figure(figsize=(8, 3))
    plt.plot(h["epoch"], h["lr"])
    plt.xlabel("epoch"); plt.ylabel("lr"); plt.title("Learning Rate")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/lr_schedule.png"); plt.close()

    logging.info(f"Plots saved → {plot_dir}")
