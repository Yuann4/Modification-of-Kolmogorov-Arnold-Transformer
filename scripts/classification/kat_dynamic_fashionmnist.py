"""KAT + Dynamic Conv — full 10-epoch training on FashionMNIST.

Trains KAT-Tiny with KAN-routed dynamic convolution on grayscale 28×28 images.
Saves the final model and prediction visualisations.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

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
SyntheticFashionMNIST = SyntheticDataset

FASHION_CLASSES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot")


def evaluate_accuracy(model, testloader, device):
    model.eval()
    correct = total = 0
    print("\nStarting Final Evaluation...")
    with torch.no_grad():
        for inputs, labels in tqdm(testloader, desc="Testing"):
            inputs, labels = inputs.to(device), labels.to(device)
            _, predicted = model(inputs).max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    acc = 100. * correct / total
    print(f"Final Test Accuracy: {acc:.2f}%")
    return acc


def visualize_predictions(model, testloader, device, num_images=10, filename="test_result_fashionmnist.png"):
    model.eval()
    images, labels = next(iter(testloader))
    images, labels = images.to(device), labels.to(device)
    with torch.no_grad():
        _, preds = model(images).max(1)
    fig = plt.figure(figsize=(15, 6))
    for i in range(num_images):
        ax  = fig.add_subplot(2, 5, i + 1, xticks=[], yticks=[])
        img = np.clip(images[i].cpu().numpy().transpose(1, 2, 0) * 0.5 + 0.5, 0, 1)
        ax.imshow(img.squeeze(), cmap="gray")
        color = "green" if preds[i] == labels[i] else "red"
        ax.set_title(f"P:{FASHION_CLASSES[preds[i]]}\nT:{FASHION_CLASSES[labels[i]]}", color=color)
    plt.tight_layout(); plt.savefig(filename)
    print(f"Visualization saved as '{filename}'")


def main():
    BATCH_SIZE = 128
    EPOCHS     = 10
    LR         = 5e-4
    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Starting KAT + Dynamic Conv on FashionMNIST | device={DEVICE}")

    train_transform = transforms.Compose([
        transforms.RandomCrop(28, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
        transforms.RandomErasing(p=0.25, value="random"),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    try:
        print("Loading FashionMNIST...")
        trainset = torchvision.datasets.FashionMNIST("./data", train=True,  download=True, transform=train_transform)
        testset  = torchvision.datasets.FashionMNIST("./data", train=False, download=True, transform=val_transform)
        print("FashionMNIST loaded")
    except Exception as e:
        print(f"Download failed ({type(e).__name__}): using synthetic data")
        trainset = SyntheticDataset(5000, img_size=28, in_chans=1)
        testset  = SyntheticDataset(1000, img_size=28, in_chans=1)

    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    testloader  = DataLoader(testset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = KATModel(
        img_size=28, patch_size=4, in_chans=1, num_classes=10,
        embed_dim=192, depth=12, num_heads=3, group_size=8,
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
            loss    = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()
            _, predicted  = outputs.max(1)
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

    torch.save(model.state_dict(), "kat_dynamic_fashionmnist.pth")
    evaluate_accuracy(model, testloader, DEVICE)
    visualize_predictions(model, testloader, DEVICE)


if __name__ == "__main__":
    main()
