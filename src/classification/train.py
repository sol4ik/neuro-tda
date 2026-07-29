from pathlib import Path

import torch
import torchvision.transforms as T
import typer
import lightning as L
from loguru import logger
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
from typing import Dict, Tuple

from src.tvsd_dataset import TVSDDataset, LabeledTVSD
from src.utils import load_config
from src.classification.model import VisionModel
from src.classification.trainer import VisionTrainer


app = typer.Typer(pretty_exceptions_enable=False)
torch.manual_seed(42)


def build_transforms(cfg: Dict) -> Tuple[T.Compose, T.Compose]:
    """Build train/val transforms from the 'transforms' config section.

    Each entry in ``augmentations`` is a list of the form
    ``[ClassName, arg1, arg2, ...]`` where ClassName is any
    ``torchvision.transforms`` class name and the remaining elements are
    passed as positional arguments to its constructor.  ``ToTensor`` and
    ``Normalize`` are always appended at the end using ``normalize_mean`` /
    ``normalize_std``.
    """

    def _make(tcfg: Dict) -> T.Compose:
        mean = tcfg.get("normalize_mean", [0.485, 0.456, 0.406])
        std  = tcfg.get("normalize_std",  [0.229, 0.224, 0.225])

        ops: list = []
        for entry in tcfg.get("augmentations", []):
            cls_name, *args = entry
            cls = getattr(T, cls_name)
            ops.append(cls(*args))

        ops += [T.ToTensor(), T.Normalize(mean=mean, std=std)]
        return T.Compose(ops)

    return _make(cfg["transforms"]["train"]), _make(cfg["transforms"]["val"])


@app.command()
def main(
    config_path: str = typer.Argument(help="path to experiment configuration file")
):
    logger.info(f"Setting up train experiment from {config_path}")
    cfg = load_config(config_path)

    train_transform, val_transform = build_transforms(cfg)

    data_cfg = cfg["data"]
    region = data_cfg.get("region", "ALL")
    monkey = data_cfg.get("monkey")
    mapping_path = data_cfg.get("mapping_path") if region != "ALL" else None
    logger.info(f"Loading data for {region} region of {monkey}")

    root_path = Path(data_cfg["root_path"])
    dataset = LabeledTVSD(TVSDDataset(
        mua_path=root_path / data_cfg["mua_path"],
        metadata_path=root_path / data_cfg["metadata_path"],
        images_root=root_path / data_cfg["images_root"],
        monkey=monkey,
        mapping_path=root_path / mapping_path,
        region=region,
        split="train",
        transform=train_transform,
    ))
    train_ds, val_ds = train_test_split(
        dataset,
        test_size=0.2,
        shuffle=True,
        random_state=42,
    )

    logger.info(
        f"Train: {len(train_ds)} images | Val: {len(val_ds)} images | "
        f"Classes: {dataset.n_classes} | MUA channels: {dataset.tvsd.n_channels}"
    )

    tcfg = cfg["training"]
    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True,
        num_workers=tcfg.get("num_workers", 4), pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=tcfg["batch_size"], shuffle=False,
        num_workers=tcfg.get("num_workers", 4), pin_memory=True,
    )

    mcfg = cfg["model"]
    model = VisionModel(
        model_name=mcfg["name"],
        n_classes=dataset.n_classes,
        embedding_layer=mcfg["embedding_layer"],
        head_layer=mcfg["head_layer"],
        pretrained=mcfg.get("pretrained", True),
    )
    logger.info(
        f"Model: {mcfg['name']} | embedding: '{mcfg['embedding_layer']}' "
        f"| head: '{mcfg['head_layer']}'"
    )

    lit_model = VisionTrainer(model, cfg)

    tb_cfg = cfg["tensorboard"]
    tb_logger = TensorBoardLogger(
        save_dir=tb_cfg["log_dir"],
        name=tb_cfg.get("run_name", ""),
    )

    es_cfg = tcfg.get("early_stopping", {})
    early_stopping = EarlyStopping(
        monitor=es_cfg.get("monitor", "val_loss"),
        patience=es_cfg.get("patience", 10),
        mode=es_cfg.get("mode", "min"),
        min_delta=es_cfg.get("min_delta", 0.0),
    )

    trainer = L.Trainer(
        max_epochs=tcfg["epochs"],
        logger=tb_logger,
        enable_checkpointing=True,
        default_root_dir=tb_cfg["log_dir"],
        callbacks=[early_stopping],
    )
    trainer.fit(lit_model, train_loader, val_loader)


if __name__ == "__main__":
    app()
