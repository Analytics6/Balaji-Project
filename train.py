import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from cnn_models import CXRClassifier, CNNEncoder
from dataset import ChestXrayTrainingDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train a chest X-ray CNN classifier on labeled case data.")
    parser.add_argument("--train-json", type=str, required=True, help="Path to training JSON dataset")
    parser.add_argument("--val-json", type=str, default=None, help="Path to validation JSON dataset")
    parser.add_argument("--output-model", type=str, default="models/cnn_classifier.pth", help="Path to save trained model")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default=None, help="Torch device to use")
    return parser.parse_args()


def build_dataloaders(train_json: str, val_json: str | None, batch_size: int, device: torch.device):
    train_dataset = ChestXrayTrainingDataset(train_json)
    val_dataset = ChestXrayTrainingDataset(val_json, label_names=train_dataset.label_names) if val_json else None

    if val_dataset is None:
        train_size = int(len(train_dataset) * 0.8)
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader, train_dataset.label_names


def train(model: CXRClassifier, train_loader: DataLoader, val_loader: DataLoader, epochs: int, device: torch.device):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch}/{epochs} - train_loss={avg_loss:.4f} val_loss={val_loss:.4f}")

    return model


def evaluate(model: CXRClassifier, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += loss.item()
    return total_loss / len(loader)


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader, val_loader, label_names = build_dataloaders(args.train_json, args.val_json, args.batch_size, device)

    classifier = CXRClassifier(num_labels=len(label_names), encoder=CNNEncoder(device=str(device)))
    classifier.to(device)
    classifier = train(classifier, train_loader, val_loader, args.epochs, device)

    output_path = Path(args.output_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": classifier.state_dict(), "labels": label_names}, output_path)
    print(f"Saved trained model to: {output_path}")


if __name__ == "__main__":
    main()
