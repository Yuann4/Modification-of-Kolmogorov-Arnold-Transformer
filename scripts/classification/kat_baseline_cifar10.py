"""KAT Baseline — full 40-epoch training on CIFAR-10.

Trains KAT-Tiny (no dynamic convolution).
Saves per-epoch checkpoints, training curves, and prediction visualisations.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from kat import KATModel, SyntheticDataset

# legacy alias
SyntheticCIFAR10 = SyntheticDataset

CIFAR10_CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2471, 0.2435, 0.2616)


def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    running_loss = correct = total = 0
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            running_loss += criterion(outputs, labels).item()
            _, predicted = outputs.max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return running_loss / len(dataloader), 100. * correct / total


def plot_metrics(history, filename="baseline_metrics_cifar10.png"):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], "b-", label="Train Loss")
    plt.plot(epochs, history["val_loss"],   "r--", label="Val Loss")
    plt.title("Baseline Loss Curve"); plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], "b-", label="Train Acc")
    plt.plot(epochs, history["val_acc"],   "r--", label="Val Acc")
    plt.title("Baseline Accuracy Curve"); plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)")
    plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename); plt.close()
    print(f"Metrics plot saved as '{filename}'")


def visualize_predictions(model, testloader, device, num_images=10, filename="baseline_prediction_cifar10.png"):
    model.eval()
    images, labels = next(iter(testloader))
    images, labels = images.to(device), labels.to(device)
    with torch.no_grad():
        _, preds = model(images).max(1)
    mean = np.array(CIFAR10_MEAN)
    std  = np.array(CIFAR10_STD)
    fig  = plt.figure(figsize=(15, 6))
    for i in range(num_images):
        ax  = fig.add_subplot(2, 5, i + 1, xticks=[], yticks=[])
        img = np.clip(std * images[i].cpu().numpy().transpose(1, 2, 0) + mean, 0, 1)
        ax.imshow(img)
        color = "green" if preds[i] == labels[i] else "red"
        ax.set_title(f"P:{CIFAR10_CLASSES[preds[i]]}\nT:{CIFAR10_CLASSES[labels[i]]}", color=color)
    plt.tight_layout(); plt.savefig(filename)
    print(f"Predictions saved as '{filename}'")


def main():
    BATCH_SIZE = 128
    EPOCHS     = 40
    LR         = 1e-3
    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Starting KAT Baseline on CIFAR-10 | device={DEVICE}")

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        transforms.RandomErasing(p=0.25, value="random"),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    try:
        print("Loading CIFAR-10...")
        full_aug   = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=train_transform)
        full_clean = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=val_transform)
        testset    = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=val_transform)
        print("CIFAR-10 loaded")
    except Exception as e:
        print(f"Download failed ({type(e).__name__}): using synthetic data")
        full_aug   = SyntheticDataset(5000, img_size=32, in_chans=3)
        full_clean = SyntheticDataset(5000, img_size=32, in_chans=3)
        testset    = SyntheticDataset(1000, img_size=32, in_chans=3)

    g = torch.Generator().manual_seed(42)
    n_train = int(0.9 * len(full_aug))
    idx_train, idx_val = torch.utils.data.random_split(range(len(full_aug)), [n_train, len(full_aug) - n_train], generator=g)
    train_ds = torch.utils.data.Subset(full_aug,   idx_train.indices)
    val_ds   = torch.utils.data.Subset(full_clean, idx_val.indices)

    trainloader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
    valloader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    testloader  = DataLoader(testset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = KATModel(
        img_size=32, patch_size=4, in_chans=3, num_classes=10,
        embed_dim=192, depth=12, num_heads=3, group_size=8,
        use_dynamic_conv=False,
    ).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    history   = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    ckpt_dir  = "./checkpoints_baseline"
    os.makedirs(ckpt_dir, exist_ok=True)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = correct = total = 0
        pbar = tqdm(trainloader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss    = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            _, predicted  = outputs.max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            pbar.set_postfix({"Loss": running_loss / total, "Acc": 100. * correct / total})
        scheduler.step()

        val_loss, val_acc = evaluate_model(model, valloader, criterion, DEVICE)
        print(f"Epoch {epoch+1} | Val Loss {val_loss:.4f} | Val Acc {val_acc:.2f}%")
        history["train_loss"].append(running_loss / total)
        history["train_acc"].append(100. * correct / total)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": running_loss / total, "val_acc": val_acc},
                   os.path.join(ckpt_dir, f"kat_baseline_epoch_{epoch+1}.pth"))
        print("-" * 30)

    torch.save(model.state_dict(), "kat_baseline_cifar10.pth")
    plot_metrics(history)
    visualize_predictions(model, testloader, DEVICE)


if __name__ == "__main__":
    main()
