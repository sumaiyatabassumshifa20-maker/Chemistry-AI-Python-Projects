"""
Training script for spectroscopy analysis models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score, mean_absolute_error
import os

from data_utils import (create_sample_ir_dataset, create_sample_nmr_dataset,
                       create_sample_uv_vis_dataset, SpectrumDataset)
from models import get_model


def train_classification_epoch(model, dataloader, optimizer, criterion, device):
    """Train classification model for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for spectra, labels in dataloader:
        spectra = spectra.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(spectra)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)

    return avg_loss, accuracy


def evaluate_classification(model, dataloader, criterion, device):
    """Evaluate classification model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for spectra, labels in dataloader:
            spectra = spectra.to(device)
            labels = labels.to(device)

            outputs = model(spectra)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)

    return avg_loss, accuracy, conf_matrix


def train_regression_epoch(model, dataloader, optimizer, criterion, device):
    """Train regression model for one epoch."""
    model.train()
    total_loss = 0

    for spectra, targets in dataloader:
        spectra = spectra.to(device)
        targets = targets.to(device).unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(spectra)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate_regression(model, dataloader, criterion, device):
    """Evaluate regression model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for spectra, targets in dataloader:
            spectra = spectra.to(device)
            targets = targets.to(device).unsqueeze(1)

            outputs = model(spectra)
            loss = criterion(outputs, targets)

            total_loss += loss.item()

            all_preds.extend(outputs.cpu().numpy().flatten())
            all_targets.extend(targets.cpu().numpy().flatten())

    avg_loss = total_loss / len(dataloader)
    r2 = r2_score(all_targets, all_preds)
    mae = mean_absolute_error(all_targets, all_preds)

    return avg_loss, r2, mae


def train_ir_classifier():
    """Train IR spectrum classifier."""
    print("\n" + "="*60)
    print("Training IR Spectrum Classifier")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataset
    print("\nCreating IR dataset...")
    spectra, labels, class_names = create_sample_ir_dataset(n_samples=2000)
    print(f"Dataset size: {len(spectra)}")
    print(f"Classes: {class_names}")

    dataset = SpectrumDataset(spectra, labels, label_type='classification')

    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Create model
    model = get_model('cnn', input_length=3600, num_classes=len(class_names))
    model = model.to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # Train
    best_accuracy = 0
    patience = 10
    patience_counter = 0

    for epoch in range(50):
        train_loss, train_acc = train_classification_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, conf_matrix = evaluate_classification(model, val_loader, criterion, device)

        scheduler.step(val_acc)

        if (epoch + 1) % 5 == 0:
            print(f"\nEpoch {epoch+1}/50")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            patience_counter = 0
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(model.state_dict(), 'checkpoints/ir_classifier.pt')
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    print(f"\nBest validation accuracy: {best_accuracy:.4f}")
    print("Model saved to checkpoints/ir_classifier.pt")

    # Load best model and show confusion matrix
    model.load_state_dict(torch.load('checkpoints/ir_classifier.pt'))
    _, _, conf_matrix = evaluate_classification(model, val_loader, criterion, device)

    print("\nConfusion Matrix:")
    print(conf_matrix)

    return model


def train_nmr_regressor():
    """Train NMR spectrum regressor."""
    print("\n" + "="*60)
    print("Training NMR Spectrum Regressor")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataset
    print("\nCreating NMR dataset...")
    spectra, targets = create_sample_nmr_dataset(n_samples=1500)
    print(f"Dataset size: {len(spectra)}")

    dataset = SpectrumDataset(spectra, targets, label_type='regression')

    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Create model
    model = get_model('regressor', input_length=1200, output_dim=1)
    model = model.to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training setup
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # Train
    best_r2 = -float('inf')
    patience = 10
    patience_counter = 0

    for epoch in range(50):
        train_loss = train_regression_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_r2, val_mae = evaluate_regression(model, val_loader, criterion, device)

        scheduler.step(val_r2)

        if (epoch + 1) % 5 == 0:
            print(f"\nEpoch {epoch+1}/50")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val R²: {val_r2:.4f}, Val MAE: {val_mae:.4f}")

        # Save best model
        if val_r2 > best_r2:
            best_r2 = val_r2
            patience_counter = 0
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(model.state_dict(), 'checkpoints/nmr_regressor.pt')
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    print(f"\nBest validation R²: {best_r2:.4f}")
    print("Model saved to checkpoints/nmr_regressor.pt")

    return model


def main():
    """Main training function."""
    print("Spectroscopy Analyzer - Training")
    print("="*60)

    # Train IR classifier
    ir_model = train_ir_classifier()

    # Train NMR regressor
    nmr_model = train_nmr_regressor()

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nModels saved:")
    print("  - checkpoints/ir_classifier.pt")
    print("  - checkpoints/nmr_regressor.pt")


if __name__ == "__main__":
    main()
