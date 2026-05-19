"""
Train AlexNetManifold model on THINGS dataset with topological signature loss.
"""
import os
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import precision_score, top_k_accuracy_score

from torch_topological.nn import SignatureLoss, VietorisRipsComplex

THINGS_ROOT = "../THINGS-database/osfstorage/object_images"

TR = 1.5
# PCA components 
N_PCS = 5     
N_ROI_GROUPS = 5     
HRF_SHIFT = 3
N_ROIS = 200

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info(f"Device: {device}")


class ImageLoopDataset(Dataset):
    """
    Returns (image [3,224,224], point_cloud [T,P], loop_prob scalar, category long).
    """
    def __init__(self, df: pd.DataFrame, root: str, target_col: str = "loop_prob", cat_col: str = "category", cat_to_idx: dict = None):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.target_col = target_col

        if cat_to_idx is not None:
            self.cat_to_idx = cat_to_idx
        else:
            unique_cats = sorted(self.df[cat_col].dropna().unique())
            self.cat_to_idx = {c: i for i, c in enumerate(unique_cats)}

        self.n_classes = len(self.cat_to_idx)
        self.df = self.df.copy()
        self.df["cat_idx"] = (
            self.df[cat_col].map(self.cat_to_idx).fillna(-1).astype(int)
        )

        self.tf = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self.tf(Image.open(os.path.join(self.root, row["img_path"])).convert("RGB"))
        pc = torch.from_numpy(np.load(row["pointcloud_path"]))
        y = torch.tensor(float(row[self.target_col]), dtype=torch.float32)
        cat = torch.tensor(int(row["cat_idx"]), dtype=torch.long)
        return img, pc, y, cat


class ManifoldReconstructionLayer(nn.Module):
    """
    Contracts noisy fMRI point cloud to the latent manifold.
    """
    def __init__(self, r0=1.0, r1=0.01, r2=1.0, k=3):
        super().__init__()
        self.log_r0 = nn.Parameter(torch.tensor(r0).log())
        self.log_r1 = nn.Parameter(torch.tensor(r1).log())
        self.log_r2 = nn.Parameter(torch.tensor(r2).log())
        self.k = k

    def kernel(self, sq_dist, r):
        return (1.0 - sq_dist / (r * r + 1e-8)).clamp(min=0.0) ** self.k

    def forward(self, X):
        r0, r1, r2 = self.log_r0.exp(), self.log_r1.exp(), self.log_r2.exp()
        diff = X.unsqueeze(2) - X.unsqueeze(1)
        sq_dist = (diff ** 2).sum(-1)

        w0 = self.kernel(sq_dist, r0)
        alpha = w0 / (w0.sum(-1, keepdim=True) + 1e-8)
        F_x = torch.bmm(alpha, X)
        dir_n = F.normalize(F_x - X, dim=-1)

        u_s = (diff * dir_n.unsqueeze(2)).sum(-1, keepdim=True)
        u_vec = u_s * dir_n.unsqueeze(2)
        v_vec = diff - u_vec
        wu = self.kernel((u_vec ** 2).sum(-1), r2)
        wv = self.kernel((v_vec ** 2).sum(-1), r1)
        beta = wu * wv
        beta = beta / (beta.sum(-1, keepdim=True) + 1e-8)
        return torch.bmm(beta, X)



class AlexNetManifold(nn.Module):
    """
    AlexNet image encoder with manifold regularization.
    """
    def __init__(self, latent_d=32, t=N_ROI_GROUPS, p=N_PCS, n_classes=1854, pretrained=False, freeze_backbone=False):
        super().__init__()
        self.t, self.p, self.d = t, p, latent_d

        weights = models.AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.alexnet(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        self.embedder = nn.Sequential(*list(base.classifier.children())[:-1])

        if freeze_backbone:
            for p in list(self.features.parameters()) + list(self.embedder.parameters()):
                p.requires_grad_(False)
            logging.info("[model] Backbone FROZEN")
        else:
            logging.info("[model] Backbone TRAINABLE")

        self.proj = nn.Linear(4096, latent_d)
        self.cls_head = nn.Sequential(
            nn.Linear(4096, 512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, n_classes),
        )

        self.head = nn.Sequential(
            nn.Linear(latent_d, 64), nn.GELU(),
            nn.Linear(64, 1),
        )
        self.mrl = ManifoldReconstructionLayer()
        out_dim = t * p
        self.decoder = nn.Sequential(
            nn.Linear(latent_d, 128), nn.GELU(),
            nn.Linear(128,      256), nn.GELU(),
            nn.Linear(256,  out_dim),
        )

    def encode_image(self, img):
        x = self.avgpool(self.features(img))
        x = torch.flatten(x, 1)
        embed = self.embedder(x)
        Z = self.proj(embed)
        return embed, Z

    def forward(self, img, pc):
        embed, Z = self.encode_image(img)
        Y = self.mrl(pc)
        X_hat = self.decoder(Z).view(Z.shape[0], self.t, self.p)
        pred = self.head(Z).squeeze(-1)
        logits = self.cls_head(embed)
        return pred, logits, Z, Y, X_hat

vr = VietorisRipsComplex(dim=2)
sig_loss_fn = SignatureLoss(p=2, normalise=True, dimensions=[0, 1, 2])

def topological_signature_loss(Y, Z):
    Y_flat = Y.flatten(1)
    pi_Y = vr(Y_flat)
    pi_Z = vr(Z)
    return sig_loss_fn([Y_flat, pi_Y], [Z, pi_Z])

ce_loss_fn = nn.CrossEntropyLoss()

def compute_loss(logits, cat, Z, Y, *, lam=0.5):
    l_topo = topological_signature_loss(Y, Z)
    l_ce = ce_loss_fn(logits, cat)
    total = (1.0 - lam) * l_ce + lam * l_topo
    return total, l_topo, l_ce

def evaluate(model, dl, n_classes, device):
    model.eval()
    ce_sum = 0.0
    correct = total = 0
    all_logits, all_targets = [], []

    with torch.no_grad():
        for img, pc, y, cat in dl:
            img, pc, cat = img.to(device), pc.to(device), cat.to(device)
            _, logits, _, _, _ = model(img, pc)
            ce_sum  += F.cross_entropy(logits, cat, reduction="sum").item()
            preds = logits.argmax(1)
            correct += (preds == cat).sum().item()
            total   += cat.shape[0]

            all_logits.append(logits.cpu())
            all_targets.append(cat.cpu())

    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)

    top1 = correct / max(total, 1)
    ce = ce_sum / max(total, 1)

    top5 = 0.0
    if n_classes >= 5:
        try:
            top5 = top_k_accuracy_score(
                all_targets.numpy(),
                all_logits.numpy(),
                k=5, labels=list(range(n_classes))
            )
        except Exception:
            top5 = 0.0
    prec = precision_score(
        all_targets.numpy(), all_logits.argmax(1).numpy(),
        average="macro", zero_division=0
    )

    return {"top1": top1, "top5": top5, "ce": ce, "precision": prec}


def train(
    train_df, val_df, cat_to_idx, n_classes,
    things_root=THINGS_ROOT, n_epochs=200, batch_size=16, lr=1e-4,
    latent_d=32, pretrained=False, freeze_backbone=False,
    lam=0.5,
    log_every=20, nan_patience=3,
    early_stopping_patience=20,
):
    early_stopping_counter = 0
    train_ds = ImageLoopDataset(train_df, things_root, cat_to_idx=cat_to_idx)
    val_ds = ImageLoopDataset(val_df, things_root, cat_to_idx=cat_to_idx)
    eff_batch = min(batch_size, len(train_ds))
    train_dl = DataLoader(train_ds, batch_size=eff_batch, shuffle=True, num_workers=0, drop_last=False)
    val_dl = DataLoader(val_ds,   batch_size=eff_batch, shuffle=False, num_workers=0, drop_last=False)

    logging.info(f"Train: {len(train_ds)} | Val: {len(val_ds)} | "
          f"Classes: {n_classes} | Latent: {latent_d} | "
          f"Pretrained: {pretrained} | Frozen: {freeze_backbone}")

    model = AlexNetManifold(
        latent_d=latent_d, t=N_ROI_GROUPS, p=N_PCS, n_classes=n_classes,
        pretrained=pretrained, freeze_backbone=freeze_backbone,
    ).to(device)

    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)

    history = []
    nan_streak = 0
    best_val_top1 = 0.0
    keys = ["total", "topo", "ce"]

    for epoch in range(n_epochs):
        model.train()
        acc = {k: 0.0 for k in keys}
        n_valid = 0

        for img, pc, y, cat in train_dl:
            img, pc, y, cat = (img.to(device), pc.to(device), y.to(device),  cat.to(device))
            _, logits, Z, Y, _ = model(img, pc)
            total, l_topo, l_ce = compute_loss(logits, cat, Z, Y,lam=lam)

            if not torch.isfinite(total):
                logging.info(f"[epoch {epoch}] non-finite total: batch skipped")
                continue

            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if all(p.grad is None or torch.isfinite(p.grad).all()
                   for p in model.parameters()):
                opt.step()

            for k, v in zip(keys, [total, l_topo, l_ce]):
                acc[k] += v.item()
            n_valid += 1

        val_metrics = evaluate(model, val_dl,   n_classes, device)
        train_metrics = evaluate(model, train_dl, n_classes, device)

        sched.step(val_metrics["ce"])

        if val_metrics["top1"] > best_val_top1:
            best_val_top1 = val_metrics["top1"]
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1

        n_b = max(n_valid, 1)
        row = {k: v / n_b for k, v in acc.items()}
        row.update({
            "epoch":          epoch,
            "train_top1":     train_metrics["top1"],
            "train_top5":     train_metrics["top5"],
            "val_top1":       val_metrics["top1"],
            "val_top5":       val_metrics["top5"],
            "val_ce":         val_metrics["ce"],
            "val_precision":  val_metrics["precision"],
            "best_val_top1":  best_val_top1,
            "lr":             opt.param_groups[0]["lr"],
        })
        history.append(row)

        if n_valid == 0:
            nan_streak += 1
        else:
            nan_streak = 0

        if epoch % log_every == 0:
            logging.info(
                f"epoch {epoch:3d} | "
                f"topo={row['topo']:.4f}  "
                f"ce={row['ce']:.4f} | "
                f"train_top1={train_metrics['top1']:.3f}  "
                f"val_top1={val_metrics['top1']:.3f}  "
                f"val_top5={val_metrics['top5']:.3f}  "
                f"lr={row['lr']:.2e}"
            )

        if nan_streak >= nan_patience:
            logging.info(f"\nStopping:{nan_streak} consecutive all-NaN epochs.")
            break
    
        if early_stopping_counter >= early_stopping_patience:
            logging.info(f"Early stopping at epoch {epoch}: no improvement for {early_stopping_patience} epochs.")
            break

    return model, pd.DataFrame(history)
