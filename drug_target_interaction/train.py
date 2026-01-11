"""
Training script for drug-target interaction models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os

from data_utils import DrugTargetDataset, DrugTargetPairDataset
from models import get_model


def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    predictions = []
    targets = []

    for drug, protein, label in train_loader:
        drug = drug.to(device)
        protein = protein.to(device)
        label = label.to(device).unsqueeze(1)

        optimizer.zero_grad()
        output = model(drug, protein)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predictions.extend((output > 0.5).cpu().numpy())
        targets.extend(label.cpu().numpy())

    avg_loss = total_loss / len(train_loader)
    accuracy = accuracy_score(targets, predictions)

    return avg_loss, accuracy


def evaluate(model, val_loader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    predictions = []
    probabilities = []
    targets = []

    with torch.no_grad():
        for drug, protein, label in val_loader:
            drug = drug.to(device)
            protein = protein.to(device)
            label = label.to(device).unsqueeze(1)

            output = model(drug, protein)
            loss = criterion(output, label)

            total_loss += loss.item()
            predictions.extend((output > 0.5).cpu().numpy())
            probabilities.extend(output.cpu().numpy())
            targets.extend(label.cpu().numpy())

    avg_loss = total_loss / len(val_loader)
    predictions = np.array(predictions).flatten()
    probabilities = np.array(probabilities).flatten()
    targets = np.array(targets).flatten()

    accuracy = accuracy_score(targets, predictions)
    precision = precision_score(targets, predictions, zero_division=0)
    recall = recall_score(targets, predictions, zero_division=0)
    f1 = f1_score(targets, predictions, zero_division=0)

    try:
        auc = roc_auc_score(targets, probabilities)
    except:
        auc = 0.5

    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }

    return metrics


def train_model(model, train_loader, val_loader, device, num_epochs=50,
                learning_rate=0.001):
    """
    Train drug-target interaction model.

    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to train on
        num_epochs: Number of epochs
        learning_rate: Learning rate

    Returns:
        Trained model and history
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCELoss()

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []
    }

    best_val_auc = 0
    patience = 10
    patience_counter = 0

    for epoch in range(num_epochs):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)

        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_auc'].append(val_metrics['auc'])

        # Print progress
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f}, Val AUC: {val_metrics['auc']:.4f}")

        # Early stopping
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            patience_counter = 0
            # Save best model
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(model.state_dict(), 'checkpoints/best_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    # Load best model
    model.load_state_dict(torch.load('checkpoints/best_model.pt'))

    return model, history


def main():
    """Main training function."""
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataset
    print("\nCreating sample drug-target dataset...")
    dataset_generator = DrugTargetDataset()
    df = dataset_generator.create_sample_dataset(n_samples=1000)

    print(f"Dataset size: {len(df)}")
    print(f"Positive interactions: {df['interaction'].sum()} ({df['interaction'].mean()*100:.1f}%)")

    drugs = df['drug_smiles'].tolist()
    proteins = df['target_sequence'].tolist()
    labels = df['interaction'].values

    # Split data
    train_drugs, val_drugs, train_proteins, val_proteins, train_labels, val_labels = train_test_split(
        drugs, proteins, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Create datasets and loaders
    train_dataset = DrugTargetPairDataset(train_drugs, train_proteins, train_labels)
    val_dataset = DrugTargetPairDataset(val_drugs, val_proteins, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Train CNN model
    print("\n" + "="*60)
    print("Training CNN Model")
    print("="*60)

    cnn_model = get_model('cnn', drug_dim=1024, protein_vocab_size=21, hidden_dim=256)
    cnn_model, cnn_history = train_model(cnn_model, train_loader, val_loader, device, num_epochs=50)

    os.makedirs('checkpoints', exist_ok=True)
    torch.save(cnn_model.state_dict(), 'checkpoints/cnn_model.pt')
    print("\nCNN model saved to checkpoints/cnn_model.pt")

    # Train Transformer model
    print("\n" + "="*60)
    print("Training Transformer Model")
    print("="*60)

    transformer_model = get_model('transformer', drug_dim=1024, protein_vocab_size=21, embed_dim=256)
    transformer_model, transformer_history = train_model(
        transformer_model, train_loader, val_loader, device, num_epochs=50
    )

    torch.save(transformer_model.state_dict(), 'checkpoints/transformer_model.pt')
    print("\nTransformer model saved to checkpoints/transformer_model.pt")

    # Train Siamese model
    print("\n" + "="*60)
    print("Training Siamese Network")
    print("="*60)

    siamese_model = get_model('siamese', drug_dim=1024, protein_vocab_size=21, shared_dim=256)
    siamese_model, siamese_history = train_model(
        siamese_model, train_loader, val_loader, device, num_epochs=50
    )

    torch.save(siamese_model.state_dict(), 'checkpoints/siamese_model.pt')
    print("\nSiamese model saved to checkpoints/siamese_model.pt")

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)

    # Print final results
    print("\nFinal Validation Results:")
    print(f"CNN - AUC: {cnn_history['val_auc'][-1]:.4f}, F1: {cnn_history['val_f1'][-1]:.4f}")
    print(f"Transformer - AUC: {transformer_history['val_auc'][-1]:.4f}, F1: {transformer_history['val_f1'][-1]:.4f}")
    print(f"Siamese - AUC: {siamese_history['val_auc'][-1]:.4f}, F1: {siamese_history['val_f1'][-1]:.4f}")


if __name__ == "__main__":
    main()
