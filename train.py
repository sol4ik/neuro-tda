"""
Vision model training with cross-entropy + topological signature loss.

All configuration is driven by a single YAML file:
    python train_alexnet.py train_config.yaml

The script supports any model available in torchvision.models.
The embedding layer and classification head are specified by their
dotted module path (e.g. 'classifier.5', 'fc', 'heads.head').

Loss = λ_ce  * CrossEntropy(logits, class_labels)
     + λ_topo * SignatureLoss(VR(mua_batch), VR(embedding_batch))
"""
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch_topological.nn import SignatureLoss, VietorisRipsComplex

sys.path.insert(0, str(Path(__file__).parent))
from tvsd_dataset import TVSDDataset, LabeledTVSD
from utils import load_config


def _get_module(model: nn.Module, dotted_path: str) -> nn.Module:
    """Navigate a dotted path such as 'classifier.6' or 'heads.head'."""
    node = model
    for part in dotted_path.split("."):
        node = node[int(part)] if part.isdigit() else getattr(node, part)
    return node


def _set_module(model: nn.Module, dotted_path: str, new_module: nn.Module) -> None:
    """Set a module at a dotted path."""
    parts = dotted_path.split(".")
    parent_path = ".".join(parts[:-1])
    parent = _get_module(model, parent_path) if parent_path else model
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


class VisionModel(nn.Module):
    """Wraps any torchvision model to expose (logits, embedding) from forward().

    The embedding is captured via a forward hook on ``embedding_layer``.
    The classification head at ``head_layer`` is replaced with a new
    Linear(in_features, n_classes) layer.

    Args:
        model_name: torchvision.models function name (e.g. 'alexnet', 'resnet50').
        n_classes: Number of output classes.
        embedding_layer: Dotted path to the layer whose output is used as
            the embedding for the topological loss (e.g. 'classifier.5').
        head_layer: Dotted path to the final classification layer to replace
            (e.g. 'classifier.6', 'fc', 'heads.head').
        pretrained: Whether to load ImageNet-1k weights.
    """

    def __init__(
        self,
        model_name: str,
        n_classes: int,
        embedding_layer: str,
        head_layer: str,
        pretrained: bool = True,
    ):
        super().__init__()

        # Build backbone
        weights_enum = torchvision.models.get_model_weights(model_name)
        weights = weights_enum.DEFAULT if pretrained else None
        backbone = torchvision.models.get_model(model_name, weights=weights)

        # Read in_features from the current head before replacing it
        head = _get_module(backbone, head_layer)
        if not hasattr(head, "in_features"):
            raise ValueError(
                f"head_layer '{head_layer}' is a {type(head).__name__}, "
                f"which has no in_features. Only Linear heads are supported."
            )
        in_features = head.in_features

        # Replace head with task-specific linear layer
        _set_module(backbone, head_layer, nn.Linear(in_features, n_classes))

        self.backbone = backbone
        self._embedding: Optional[torch.Tensor] = None

        # Register hook to capture the embedding layer output
        emb_module = _get_module(self.backbone, embedding_layer)
        emb_module.register_forward_hook(self._embedding_hook)

    def _embedding_hook(self, module, input, output):
        # Flatten spatial dims if present (e.g. GAP output is already flat)
        self._embedding = output.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, embedding). embedding is captured by the hook."""
        logits = self.backbone(x)
        return logits, self._embedding


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def build_transforms(cfg: Dict) -> Tuple[T.Compose, T.Compose]:
    """Build train/val transforms from the 'transforms' config section."""

    def _make(tcfg: Dict) -> T.Compose:
        ops = []
        if tcfg.get("resize"):
            ops.append(T.Resize(tcfg["resize"]))
        ops.append(T.ToTensor())
        mean = tcfg.get("normalize_mean", [0.485, 0.456, 0.406])
        std  = tcfg.get("normalize_std",  [0.229, 0.224, 0.225])
        ops.append(T.Normalize(mean=mean, std=std))
        return T.Compose(ops)

    return _make(cfg["transforms"]["train"]), _make(cfg["transforms"]["val"])


# ---------------------------------------------------------------------------
# Optimizer & scheduler factory
# ---------------------------------------------------------------------------

def build_optimizer(cfg: Dict, params) -> torch.optim.Optimizer:
    ocfg = cfg["optimizer"]
    name = ocfg["name"]
    kwargs = {k: v for k, v in ocfg.items() if k != "name"}
    cls = getattr(torch.optim, name)
    return cls(params, **kwargs)


def build_scheduler(cfg: Dict, optimizer: torch.optim.Optimizer, epochs: int):
    scfg = cfg.get("scheduler", {})
    name = scfg.get("name", "CosineAnnealingLR")
    kwargs = {k: v for k, v in scfg.items() if k not in ("name",) and v is not None}
    if name == "CosineAnnealingLR" and "T_max" not in kwargs:
        kwargs["T_max"] = epochs
    cls = getattr(torch.optim.lr_scheduler, name)
    return cls(optimizer, **kwargs)


# ---------------------------------------------------------------------------
# Training / validation
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: VisionModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ce_loss_fn: nn.CrossEntropyLoss,
    topo_loss_fn: SignatureLoss,
    vr: VietorisRipsComplex,
    lam_ce: float,
    lam_topo: float,
    device: torch.device,
    writer: SummaryWriter,
    epoch: int,
) -> Dict[str, float]:

    model.train()
    total_ce = total_topo = total_loss = total_correct = n_samples = 0

    for step, (images, mua, _meta, labels) in enumerate(loader):
        images = images.to(device)
        mua    = mua.to(device).float()
        labels = labels.to(device)

        optimizer.zero_grad()

        logits, embedding = model(images)

        ce = ce_loss_fn(logits, labels)

        topo = torch.tensor(0.0, device=device)
        if lam_topo > 0:
            pi_mua = vr(mua)
            pi_emb = vr(embedding)
            topo = topo_loss_fn([mua, pi_mua], [embedding, pi_emb])

        loss = lam_ce * ce + lam_topo * topo
        loss.backward()
        optimizer.step()

        bs = images.size(0)
        n_samples     += bs
        total_ce      += ce.item()   * bs
        total_topo    += topo.item() * bs
        total_loss    += loss.item() * bs
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

        global_step = epoch * len(loader) + step
        writer.add_scalar("train/step_loss",      loss.item(), global_step)
        writer.add_scalar("train/step_ce_loss",   ce.item(),   global_step)
        writer.add_scalar("train/step_topo_loss", topo.item(), global_step)

    return {
        "loss":      total_loss    / n_samples,
        "ce_loss":   total_ce      / n_samples,
        "topo_loss": total_topo    / n_samples,
        "accuracy":  total_correct / n_samples,
    }


@torch.no_grad()
def validate(
    model: VisionModel,
    loader: DataLoader,
    ce_loss_fn: nn.CrossEntropyLoss,
    device: torch.device,
) -> Dict[str, float]:

    model.eval()
    total_ce = total_correct = n_samples = 0

    for images, _mua, _meta, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits, _ = model(images)
        ce = ce_loss_fn(logits, labels)

        bs = images.size(0)
        n_samples     += bs
        total_ce      += ce.item() * bs
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

    return {
        "ce_loss":  total_ce      / n_samples,
        "accuracy": total_correct / n_samples,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_path: str):
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: {config_path}")

    # --- Transforms ---
    train_transform, val_transform = build_transforms(cfg)

    # --- Datasets ---
    dcfg = cfg["data"]
    region = dcfg.get("region", "ALL")
    monkey       = dcfg.get("monkey")       if region != "ALL" else None
    mapping_path = dcfg.get("mapping_path") if region != "ALL" else None

    train_ds = LabeledTVSD(TVSDDataset(
        mua_path=dcfg["mua_path"],
        metadata_path=dcfg["metadata_path"],
        images_root=dcfg["images_root"],
        monkey=monkey,
        mapping_path=mapping_path,
        region=region,
        split="train",
        transform=train_transform,
    ))
    val_ds = LabeledTVSD(TVSDDataset(
        mua_path=dcfg["mua_path"],
        metadata_path=dcfg["metadata_path"],
        images_root=dcfg["images_root"],
        monkey=monkey,
        mapping_path=mapping_path,
        region=region,
        split="test",
        transform=val_transform,
    ))

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | "
          f"Classes: {train_ds.n_classes} | MUA channels: {train_ds.tvsd.n_channels}")

    tcfg = cfg["training"]
    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True,
        num_workers=tcfg.get("num_workers", 4), pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=tcfg["batch_size"], shuffle=False,
        num_workers=tcfg.get("num_workers", 4), pin_memory=True,
    )

    # --- Model ---
    mcfg = cfg["model"]
    model = VisionModel(
        model_name=mcfg["name"],
        n_classes=train_ds.n_classes,
        embedding_layer=mcfg["embedding_layer"],
        head_layer=mcfg["head_layer"],
        pretrained=mcfg.get("pretrained", True),
    ).to(device)
    print(f"Model: {mcfg['name']} | embedding: '{mcfg['embedding_layer']}' "
          f"| head: '{mcfg['head_layer']}'")

    # --- Loss ---
    lcfg = cfg["loss"]
    lam_ce   = lcfg.get("lam_ce",   1.0)
    lam_topo = lcfg.get("lam_topo", 0.1)
    ce_loss_fn   = nn.CrossEntropyLoss()
    topo_loss_fn = SignatureLoss(p=2, normalise=True,
                                 dimensions=lcfg.get("sig_dim", 0))
    vr = VietorisRipsComplex(dim=lcfg.get("topo_dim", 1))

    # --- Optimizer & scheduler ---
    optimizer = build_optimizer(cfg, model.parameters())
    epochs    = tcfg["epochs"]
    scheduler = build_scheduler(cfg, optimizer, epochs)

    # --- TensorBoard ---
    log_dir = cfg["tensorboard"]["log_dir"]
    writer  = SummaryWriter(log_dir=log_dir)
    writer.add_text("config", yaml.dump(cfg))

    best_val_acc = 0.0
    ckpt_path = Path(log_dir) / "best_model.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer,
            ce_loss_fn, topo_loss_fn, vr,
            lam_ce, lam_topo, device, writer, epoch,
        )
        val_metrics = validate(model, val_loader, ce_loss_fn, device)
        scheduler.step()

        writer.add_scalars("epoch/loss", {
            "train_total": train_metrics["loss"],
            "train_ce":    train_metrics["ce_loss"],
            "train_topo":  train_metrics["topo_loss"],
            "val_ce":      val_metrics["ce_loss"],
        }, epoch)
        writer.add_scalars("epoch/accuracy", {
            "train": train_metrics["accuracy"],
            "val":   val_metrics["accuracy"],
        }, epoch)
        writer.add_scalar("epoch/lr", scheduler.get_last_lr()[0], epoch)

        print(
            f"Epoch {epoch+1:3d}/{epochs} | "
            f"loss {train_metrics['loss']:.4f} "
            f"(ce {train_metrics['ce_loss']:.4f}, topo {train_metrics['topo_loss']:.4f}) | "
            f"train acc {train_metrics['accuracy']:.3f} | "
            f"val acc {val_metrics['accuracy']:.3f}"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc":         best_val_acc,
                "config":          cfg,
            }, ckpt_path)
            print(f"  → Saved best model (val_acc={best_val_acc:.3f})")

    writer.add_hparams(
        hparam_dict={
            "model":     mcfg["name"],
            "lam_ce":    lam_ce,
            "lam_topo":  lam_topo,
            "lr":        cfg["optimizer"]["lr"],
            "region":    region,
        },
        metric_dict={"best_val_acc": best_val_acc},
    )
    writer.close()
    print(f"\nDone. Best val acc: {best_val_acc:.3f}  |  Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train_alexnet.py <config.yaml>")
        sys.exit(1)
    main(sys.argv[1])
