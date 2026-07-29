from typing import Dict

import torch
import torch.nn as nn
import lightning as L
from torch_topological.nn import SignatureLoss, VietorisRipsComplex

from src.classification.model import VisionModel


class VisionTrainer(L.LightningModule):
    """PyTorch Lightning module for topologically regularized vision model training.

    Args:
        model: VisionModel instance.
        cfg: Full experiment config dict.
    """

    def __init__(self, model: VisionModel, cfg: Dict):
        super().__init__()
        self.model = model
        self.cfg = cfg

        lcfg = cfg["loss"]
        self.lam = lcfg.get("lam", 0.5)
        self.ce_loss_fn   = nn.CrossEntropyLoss()
        self.topo_loss_fn = SignatureLoss(p=2, normalise=True,
                                          dimensions=lcfg.get("sig_dim", 0))
        self.vr = VietorisRipsComplex(dim=lcfg.get("topo_dim", 2))

    def forward(self, x):
        return self.model(x)

    def _compute_loss(self, images, mua, labels):
        logits, embedding = self.model(images)
        ce = self.ce_loss_fn(logits, labels)

        topo = torch.tensor(0.0, device=self.device)
        if self.lam > 0:
            pi_mua = self.vr(mua)
            pi_emb = self.vr(embedding)
            topo = self.topo_loss_fn([mua, pi_mua], [embedding, pi_emb])

        loss = ce + self.lam * topo
        # loss = (1 - self.lam) * ce + self.lam * topo
        return loss, ce, topo, logits

    def training_step(self, batch, batch_idx):
        images, mua, _meta, labels = batch
        mua = mua.float()

        loss, ce, topo, logits = self._compute_loss(images, mua, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()

        self.log_dict({
            "train/loss":      loss,
            "train/ce_loss":   ce,
            "train/topo_loss": topo,
            "train/accuracy":  acc,
        }, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, _mua, _meta, labels = batch

        logits, _ = self.model(images)
        ce  = self.ce_loss_fn(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()

        self.log_dict({
            "val/ce_loss":  ce,
            "val/accuracy": acc,
        }, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        ocfg = self.cfg["optimizer"]
        opt_cls = getattr(torch.optim, ocfg["name"])
        optimizer = opt_cls(
            self.model.parameters(),
            **{k: v for k, v in ocfg.items() if k != "name"},
        )

        scfg = self.cfg.get("scheduler", {})
        sched_name = scfg.get("name", "CosineAnnealingLR")
        sched_kwargs = {
            k: v for k, v in scfg.items()
            if k != "name" and v is not None
        }
        epochs = self.cfg["training"]["epochs"]
        if sched_name == "CosineAnnealingLR" and "T_max" not in sched_kwargs:
            sched_kwargs["T_max"] = epochs
        sched_cls = getattr(torch.optim.lr_scheduler, sched_name)
        scheduler = sched_cls(optimizer, **sched_kwargs)

        return {"optimizer": optimizer, "lr_scheduler": scheduler}
