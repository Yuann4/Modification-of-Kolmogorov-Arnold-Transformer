"""KAT + Dynamic Conv — minimal smoke-run on CIFAR-10 (or synthetic fallback).

Trains a KAT-Tiny model with KAN-routed dynamic convolution for 10 epochs.
Intended for quick iteration and CI validation, not production training.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from kat import KATModel, SyntheticDataset

# keep legacy alias for smoke_test.py compatibility
SyntheticCIFAR10 = SyntheticDataset


def main():
    BATCH_SIZE = 128
    EPOCHS = 10
    LR = 5e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Starting KAT + Dynamic Conv training on {DEVICE}...")

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    try:
        print("Attempting to download CIFAR-10...")
        trainset = torchvision.datasets.CIFAR10(root="./data", train=True,  download=True, transform=train_transform)
        testset  = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=val_transform)
        print("CIFAR-10 loaded successfully")
    except Exception as e:
        print(f"Failed to download CIFAR-10 ({type(e).__name__}): using synthetic data")
        trainset = SyntheticDataset(num_samples=5000, img_size=32, in_chans=3)
        testset  = SyntheticDataset(num_samples=1000, img_size=32, in_chans=3)

    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    testloader  = DataLoader(testset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = KATModel(
        img_size=32, patch_size=4, in_chans=3, num_classes=10,
        embed_dim=192, depth=6, num_heads=3, group_size=8,
        use_dynamic_conv=True, k_experts=4,
    ).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        running_loss = correct = total = 0
        pbar = tqdm(trainloader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            pbar.set_postfix({"Loss": running_loss / total, "Acc": 100. * correct / total})
        scheduler.step()

        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for inputs, labels in tqdm(testloader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                _, predicted = model(inputs).max(1)
                val_total   += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        print(f"Epoch {epoch+1} Valid Acc: {100. * val_correct / val_total:.2f}%")
        print("-" * 30)


if __name__ == "__main__":
    main()
