"""
VisiMed-ML Cloud Training Script (Kaggle/A100/T4)

Trains the dual-view MultiViewModel on 94,239 frontal/lateral pairs from CheXpert.
This is a self-contained standalone script that does not depend on any other backend files.

Usage on Kaggle:
  1. Upload train/, train.csv, filtered_pairs.json as a Kaggle Dataset
  2. Attach dataset with name "chexpert-small-train"
  3. Set GPU to T4 x2 / P100
  4. Run: python cloud_train.py

Output:
  thorax_model.pth - 72MB weight file
  training_log.json - per-epoch loss + AUROC metrics
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import torchxrayvision as xrv

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.05
RANDOM_SEED = 42

# Kaggle dataset paths - adjust these to match your dataset mount
DATASET_ROOT = "/kaggle/input/chexpert-small-train/"
TRAIN_CSV = os.path.join(DATASET_ROOT, "train.csv")
TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
PAIRS_JSON = os.path.join(DATASET_ROOT, "filtered_pairs.json")

PATHOLOGIES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
]

DISPLAY_TO_XRV = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Pleural Effusion": "Effusion",
}


# -----------------------------------------------------------------------------
# Model Definition (exact match to main.py)
# -----------------------------------------------------------------------------
class MultiViewModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = xrv.models.DenseNet(weights="all")
        self.l = xrv.models.DenseNet(weights="all")

        target_pathologies = list(PATHOLOGIES)
        self.indices = [
            self.f.pathologies.index(DISPLAY_TO_XRV[p]) for p in target_pathologies
        ]

    def forward(self, xf, xl):
        pf = self.f(xf)[:, self.indices]
        pl = self.l(xl)[:, self.indices]
        return torch.max(pf, pl)


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
class CheXpertDualViewDataset(Dataset):
    def __init__(
        self, pairs_json, csv_file, img_dir, target_pathologies, transform=None
    ):
        self.img_dir = img_dir
        self.transform = transform
        self.target_pathologies = target_pathologies

        with open(pairs_json, "r") as f:
            self.pairs = json.load(f)

        self.df = pd.read_csv(csv_file)
        self.df["Study_ID"] = self.df["Path"].apply(
            lambda x: "/".join(str(x).split("/")[:3])
        )
        self.study_map = self.df.groupby("Study_ID")

        print(f"Loaded {len(self.pairs)} frontal/lateral pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        study_id = f"train/{pair['patient']}/{pair['study']}"

        study_df = (
            self.study_map.get_group(study_id)
            if study_id in self.study_map.groups
            else None
        )

        labels = np.zeros(len(self.target_pathologies), dtype=np.float32)
        if study_df is not None:
            frontal_row = study_df[study_df["Path"].str.lower().str.contains("frontal")]
            if len(frontal_row) == 0:
                frontal_row = study_df.iloc[0:1]

            for i, patho in enumerate(self.target_pathologies):
                val = frontal_row.iloc[0].get(patho, 0.0)
                if pd.isna(val):
                    labels[i] = 0.0
                else:
                    labels[i] = 1.0 if val in [1.0, -1.0] else 0.0

        def load_img(path):
            if path.startswith("CheXpert-v1.0-small/"):
                path = path[len("CheXpert-v1.0-small/") :]
            full_path = os.path.join(self.img_dir, *path.split("/")[1:])
            if os.path.exists(full_path):
                return Image.open(full_path).convert("L")
            else:
                return Image.new("L", (224, 224), 0)

        f_img = load_img(pair["frontal_path"])
        l_img = load_img(pair["lateral_path"])

        if self.transform:
            f_t = self.transform(f_img)
            l_t = self.transform(l_img)

        return f_t, l_t, torch.tensor(labels)


# -----------------------------------------------------------------------------
# Transforms
# -----------------------------------------------------------------------------
def get_transforms(augment=False):
    def xrv_scale(img_tensor):
        return (img_tensor * 2048.0) - 1024.0

    transform_list = [
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ]

    if augment:
        transform_list.insert(1, transforms.RandomRotation(10))
        transform_list.insert(2, transforms.RandomHorizontalFlip(p=0.5))
        transform_list.insert(3, transforms.ColorJitter(brightness=0.1, contrast=0.1))

    transform_list.append(transforms.Lambda(xrv_scale))
    return transforms.Compose(transform_list)


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def train():
    print("=" * 70)
    print("VISIMED-ML CLOUD TRAINING ENGINE")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print()

    dataset = CheXpertDualViewDataset(
        PAIRS_JSON,
        TRAIN_CSV,
        TRAIN_DIR,
        PATHOLOGIES,
        transform=get_transforms(augment=True),
    )

    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    split = int(np.floor(VALIDATION_SPLIT * dataset_size))
    np.random.seed(RANDOM_SEED)
    np.random.shuffle(indices)

    train_indices, val_indices = indices[split:], indices[:split]
    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler = SubsetRandomSampler(val_indices)

    train_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=val_sampler,
        num_workers=2,
        pin_memory=True,
    )

    print(f"Training set: {len(train_indices)} pairs")
    print(f"Validation set: {len(val_indices)} pairs")
    print()

    model = MultiViewModel().to(DEVICE)
    print("Model loaded")

    all_labels = []
    for idx in tqdm(train_indices[:1000], desc="Computing class weights"):
        _, _, labels = dataset[idx]
        all_labels.append(labels.numpy())
    all_labels = np.array(all_labels)

    pos_counts = all_labels.sum(axis=0)
    neg_counts = len(all_labels) - pos_counts
    pos_weight = torch.tensor(neg_counts / pos_counts, dtype=torch.float32).to(DEVICE)
    print(f"Class weights: {pos_weight.cpu().numpy().round(2)}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = GradScaler()

    best_mean_auroc = 0.0
    training_log = []

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [train]")
        for batch_idx, (f_imgs, l_imgs, labels) in enumerate(progress):
            f_imgs = f_imgs.to(DEVICE, non_blocking=True)
            l_imgs = l_imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast():
                logits = model(f_imgs, l_imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            progress.set_postfix(
                {
                    "loss": f"{running_loss / (batch_idx + 1):.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                }
            )

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels_val = []

        with torch.no_grad():
            progress = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [val]")
            for batch_idx, (f_imgs, l_imgs, labels) in enumerate(progress):
                f_imgs = f_imgs.to(DEVICE, non_blocking=True)
                l_imgs = l_imgs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

                logits = model(f_imgs, l_imgs)
                loss = criterion(logits, labels)

                val_loss += loss.item()
                preds = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(preds)
                all_labels_val.append(labels.cpu().numpy())
                progress.set_postfix({"loss": f"{val_loss / (batch_idx + 1):.4f}"})

        all_preds = np.concatenate(all_preds, axis=0)
        all_labels_val = np.concatenate(all_labels_val, axis=0)

        aurocs = []
        for i, patho in enumerate(PATHOLOGIES):
            try:
                auroc = roc_auc_score(all_labels_val[:, i], all_preds[:, i])
            except:
                auroc = 0.5
            aurocs.append(auroc)
            print(f"  {patho:<18} AUROC: {auroc:.4f}")

        mean_auroc = np.mean(aurocs)
        print(f"  {'MEAN':<18} AUROC: {mean_auroc:.4f}")
        print()

        log_entry = {
            "epoch": epoch + 1,
            "train_loss": running_loss / len(train_loader),
            "val_loss": val_loss / len(val_loader),
            "mean_auroc": float(mean_auroc),
            "aurocs": [float(x) for x in aurocs],
            "lr": scheduler.get_last_lr()[0],
        }
        training_log.append(log_entry)

        if mean_auroc > best_mean_auroc:
            best_mean_auroc = mean_auroc
            torch.save(model.state_dict(), "thorax_model.pth")
            print(f"New best model saved (mean AUROC: {best_mean_auroc:.4f})")

        scheduler.step()
        print()

    with open("training_log.json", "w") as f:
        json.dump(
            {
                "config": {
                    "batch_size": BATCH_SIZE,
                    "epochs": EPOCHS,
                    "learning_rate": LEARNING_RATE,
                    "pathologies": PATHOLOGIES,
                    "device": str(DEVICE),
                    "dataset_size": dataset_size,
                    "train_size": len(train_indices),
                    "val_size": len(val_indices),
                },
                "epochs": training_log,
                "best_mean_auroc": float(best_mean_auroc),
            },
            f,
            indent=2,
        )

    print("=" * 70)
    print(f"Training complete! Best mean AUROC: {best_mean_auroc:.4f}")
    print(f"   Weights saved: thorax_model.pth")
    print(f"   Training log saved: training_log.json")
    print("=" * 70)


if __name__ == "__main__":
    train()
