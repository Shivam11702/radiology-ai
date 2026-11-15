"""
Unified classifier training script for XR, CT, MRI, and Ultrasound.
Supports multiple torchvision backbones (densenet121, resnet50, efficientnet_b0, convnext_tiny),
automatic class discovery from subdirectories, and validation temperature scaling via eval_utils.

Usage:
    python train.py --modality xr --backbone densenet121 --data-dir ../datasets/rsna --epochs 10
    python train.py --modality ct --backbone resnet50 --data-dir ../datasets/ct --epochs 10
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dl_models import BACKBONE_BUILDERS, build_classifier_model
from eval_utils import fit_temperature
from preprocessing import pad_square


class ModalityImageDataset(Dataset):
    def __init__(self, data_dir: str, use_pad_square: bool = False):
        self.data_dir = Path(data_dir)
        self.use_pad_square = use_pad_square
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.classes, self.samples = self._load_samples()

    def _load_samples(self):
        if not self.data_dir.exists():
            return [], []
        class_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()], key=lambda p: p.name.lower())
        classes = [d.name for d in class_dirs]
        samples = []
        for idx, folder in enumerate(class_dirs):
            for img_path in folder.glob("*"):
                if img_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    samples.append((str(img_path), idx))
        return classes, samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.use_pad_square:
            img = pad_square(img)
        return self.transform(img), label


def train(args):
    modality = "mri" if args.modality.lower() in {"mr", "mri"} else args.modality.lower()
    use_pad = args.pad_square or modality in {"ct", "us"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {modality.upper()} ({args.backbone}) on {device} | pad_square={use_pad}")

    dataset = ModalityImageDataset(args.data_dir, use_pad_square=use_pad)
    if len(dataset) == 0 or len(dataset.classes) < 2:
        print(f"No valid class folders/images found in {args.data_dir}")
        return

    split = int(0.8 * len(dataset))
    train_set, val_set = torch.utils.data.random_split(dataset, [split, len(dataset) - split])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model = build_classifier_model(args.backbone, len(dataset.classes)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    best_acc = 0.0
    best_val_logits = None
    best_val_labels = None
    weights_dir = Path(__file__).parent.parent / "weights"
    metrics_dir = weights_dir / "metrics"
    weights_dir.mkdir(exist_ok=True)
    metrics_dir.mkdir(exist_ok=True)

    out_stem = f"{modality}_{args.backbone}"

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = correct / total if total else 0
        scheduler.step()

        model.eval()
        val_correct = 0
        val_total = 0
        val_logits_list = []
        val_labels_list = []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_logits_list.append(outputs.cpu().numpy())
                val_labels_list.append(labels.cpu().numpy())
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = val_correct / val_total if val_total else 0
        print(
            f"Epoch {epoch+1}/{args.epochs} | Loss: {running_loss/max(1, len(train_loader)):.4f} | "
            f"Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}"
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            best_val_logits = np.concatenate(val_logits_list, axis=0) if val_logits_list else None
            best_val_labels = np.concatenate(val_labels_list, axis=0) if val_labels_list else None
            torch.save(model.state_dict(), weights_dir / f"{out_stem}.pt")
            print(f"  Saved best model to weights/{out_stem}.pt (val_acc={val_acc:.3f})")

    temperature = 1.0
    if best_val_logits is not None and best_val_labels is not None and len(best_val_labels) > 0:
        temperature = fit_temperature(best_val_logits, best_val_labels)

    meta = {
        "modality": modality,
        "backbone": args.backbone,
        "classes": dataset.classes,
        "temperature": temperature,
        "test_metrics": {"accuracy": best_acc},
    }
    with open(metrics_dir / f"{out_stem}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Training complete. Best val accuracy: {best_acc:.3f} | Temperature: {temperature:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", default="xr", choices=["xr", "ct", "mr", "mri", "us"])
    parser.add_argument("--backbone", default="densenet121", choices=list(BACKBONE_BUILDERS))
    parser.add_argument("--data-dir", default="../datasets/rsna")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pad-square", action="store_true")
    args = parser.parse_args()
    train(args)
