"""
Training script for molecular property prediction models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader as GeometricDataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from typing import List, Tuple
import os
from tqdm import tqdm

from data_utils import MoleculeFeaturizer, load_molecule_dataset, create_sample_dataset
from models import MoleculeGNN, SMILESTransformer, SMILESTokenizer


class MoleculeGraphDataset(Dataset):
    """Dataset for molecular graphs."""

    def __init__(self, smiles_list: List[str], targets: np.ndarray, featurizer: MoleculeFeaturizer):
        self.smiles_list = smiles_list
        self.targets = targets
        self.featurizer = featurizer

        # Pre-compute graphs
        self.graphs = []
        self.valid_indices = []

        for idx, smiles in enumerate(tqdm(smiles_list, desc="Creating molecular graphs")):
            graph = featurizer.smiles_to_graph(smiles)
            if graph is not None:
                self.graphs.append(graph)
                self.valid_indices.append(idx)

        self.targets = targets[self.valid_indices]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        target = torch.tensor([self.targets[idx]], dtype=torch.float)
        graph.y = target
        return graph


class SMILESDataset(Dataset):
    """Dataset for SMILES sequences."""

    def __init__(self, smiles_list: List[str], targets: np.ndarray,
                 tokenizer: SMILESTokenizer, max_length: int = 200):
        self.smiles_list = smiles_list
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        tokens = self.tokenizer.encode(smiles, self.max_length)
        target = torch.tensor([self.targets[idx]], dtype=torch.float)
        mask = (tokens != 0).float()
        return tokens, mask, target


def train_gnn_model(train_loader, val_loader, model, device, num_epochs: int = 50,
                    learning_rate: float = 0.001):
    """
    Train GNN model.

    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        model: GNN model
        device: Device to train on
        num_epochs: Number of training epochs
        learning_rate: Learning rate

    Returns:
        Trained model and training history
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    history = {'train_loss': [], 'val_loss': [], 'val_r2': []}

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch in train_loader:
            batch = batch.to(device)

            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch.y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        predictions = []
        targets = []

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                output = model(batch)
                loss = criterion(output, batch.y)
                val_loss += loss.item()

                predictions.extend(output.cpu().numpy())
                targets.extend(batch.y.cpu().numpy())

        val_loss /= len(val_loader)
        predictions = np.array(predictions)
        targets = np.array(targets)
        val_r2 = r2_score(targets, predictions)
        val_mae = mean_absolute_error(targets, predictions)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_r2'].append(val_r2)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Val R2: {val_r2:.4f}, "
                  f"Val MAE: {val_mae:.4f}")

    return model, history


def train_transformer_model(train_loader, val_loader, model, device, num_epochs: int = 50,
                            learning_rate: float = 0.001):
    """
    Train SMILES Transformer model.

    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        model: Transformer model
        device: Device to train on
        num_epochs: Number of training epochs
        learning_rate: Learning rate

    Returns:
        Trained model and training history
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    history = {'train_loss': [], 'val_loss': [], 'val_r2': []}

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for tokens, mask, targets in train_loader:
            tokens = tokens.to(device)
            mask = mask.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            output = model(tokens, mask)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        predictions = []
        target_list = []

        with torch.no_grad():
            for tokens, mask, targets in val_loader:
                tokens = tokens.to(device)
                mask = mask.to(device)
                targets = targets.to(device)

                output = model(tokens, mask)
                loss = criterion(output, targets)
                val_loss += loss.item()

                predictions.extend(output.cpu().numpy())
                target_list.extend(targets.cpu().numpy())

        val_loss /= len(val_loader)
        predictions = np.array(predictions)
        target_list = np.array(target_list)
        val_r2 = r2_score(target_list, predictions)
        val_mae = mean_absolute_error(target_list, predictions)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_r2'].append(val_r2)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Val R2: {val_r2:.4f}, "
                  f"Val MAE: {val_mae:.4f}")

    return model, history


def main():
    """Main training function."""
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create sample dataset
    print("Creating sample dataset...")
    df = create_sample_dataset(n_samples=500)
    smiles_list = df['smiles'].tolist()
    targets = df['solubility'].values

    # Split data
    train_smiles, val_smiles, train_targets, val_targets = train_test_split(
        smiles_list, targets, test_size=0.2, random_state=42
    )

    # Train GNN model
    print("\n" + "="*50)
    print("Training GNN Model")
    print("="*50)

    featurizer = MoleculeFeaturizer()
    train_dataset = MoleculeGraphDataset(train_smiles, train_targets, featurizer)
    val_dataset = MoleculeGraphDataset(val_smiles, val_targets, featurizer)

    train_loader = GeometricDataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = GeometricDataLoader(val_dataset, batch_size=32, shuffle=False)

    gnn_model = MoleculeGNN(node_feature_dim=20, hidden_dim=128, num_layers=3, output_dim=1)
    gnn_model, gnn_history = train_gnn_model(train_loader, val_loader, gnn_model, device, num_epochs=50)

    # Save GNN model
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(gnn_model.state_dict(), 'checkpoints/gnn_model.pt')
    print("\nGNN model saved to checkpoints/gnn_model.pt")

    # Train Transformer model
    print("\n" + "="*50)
    print("Training SMILES Transformer Model")
    print("="*50)

    tokenizer = SMILESTokenizer()
    train_dataset_transformer = SMILESDataset(train_smiles, train_targets, tokenizer)
    val_dataset_transformer = SMILESDataset(val_smiles, val_targets, tokenizer)

    train_loader_transformer = DataLoader(train_dataset_transformer, batch_size=32, shuffle=True)
    val_loader_transformer = DataLoader(val_dataset_transformer, batch_size=32, shuffle=False)

    transformer_model = SMILESTransformer(vocab_size=len(tokenizer.vocab), embedding_dim=128,
                                         num_layers=4, output_dim=1)
    transformer_model, transformer_history = train_transformer_model(
        train_loader_transformer, val_loader_transformer, transformer_model, device, num_epochs=50
    )

    # Save Transformer model
    torch.save(transformer_model.state_dict(), 'checkpoints/transformer_model.pt')
    print("\nTransformer model saved to checkpoints/transformer_model.pt")

    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)


if __name__ == "__main__":
    main()
