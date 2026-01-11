"""
Training script for reaction outcome prediction.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from tqdm import tqdm
import os

from data_utils import (ReactionSMILESTokenizer, create_sample_reaction_dataset,
                       ReactionDataset, ReactionDataProcessor)
from models import ReactionTransformer


def train_epoch(model, dataloader, optimizer, criterion, device, clip_grad=1.0):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0

    progress_bar = tqdm(dataloader, desc="Training")

    for batch in progress_bar:
        src = batch['src'].to(device)
        tgt = batch['tgt'].to(device)

        # Teacher forcing: use tgt[:-1] as input, predict tgt[1:]
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        optimizer.zero_grad()

        # Forward pass
        logits = model(src, tgt_input)

        # Compute loss
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_output.reshape(-1)
        )

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        progress_bar.set_postfix({'loss': loss.item()})

    return total_loss / num_batches


def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            logits = model(src, tgt_input)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                tgt_output.reshape(-1)
            )

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def calculate_accuracy(model, dataloader, tokenizer, device, num_samples=100):
    """
    Calculate exact match accuracy on a subset of data.

    Args:
        model: Trained model
        dataloader: Data loader
        tokenizer: Tokenizer
        device: Device
        num_samples: Number of samples to evaluate

    Returns:
        Accuracy (fraction of exact matches)
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            if total >= num_samples:
                break

            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            true_products = batch['products']

            # Greedy decoding
            batch_size = src.size(0)
            memory = model.encode(src)

            for i in range(batch_size):
                if total >= num_samples:
                    break

                # Decode for this sample
                decoder_input = torch.tensor([[tokenizer.sos_token_id]], dtype=torch.long).to(device)

                for _ in range(200):
                    logits = model.decode(decoder_input, memory[i:i+1])
                    next_token = logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
                    decoder_input = torch.cat([decoder_input, next_token], dim=1)

                    if next_token.item() == tokenizer.eos_token_id:
                        break

                # Decode prediction
                pred_ids = decoder_input[0].cpu().tolist()
                pred_smiles = tokenizer.decode(pred_ids, skip_special_tokens=True)

                # Compare
                true_smiles = true_products[i]
                processor = ReactionDataProcessor(tokenizer)

                # Canonicalize both for fair comparison
                pred_canonical = processor.canonicalize_smiles(pred_smiles)
                true_canonical = processor.canonicalize_smiles(true_smiles)

                if pred_canonical and true_canonical and pred_canonical == true_canonical:
                    correct += 1

                total += 1

    return correct / total if total > 0 else 0


def train_model(model, train_loader, val_loader, tokenizer, device,
                num_epochs=50, learning_rate=0.0001, warmup_steps=4000):
    """
    Train reaction prediction model.

    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        tokenizer: Tokenizer
        device: Device
        num_epochs: Number of epochs
        learning_rate: Peak learning rate
        warmup_steps: Number of warmup steps

    Returns:
        Trained model and history
    """
    model = model.to(device)

    # Loss function (ignore padding)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9)

    # Learning rate scheduler
    def lr_lambda(step):
        if step == 0:
            step = 1
        return min(step ** (-0.5), step * warmup_steps ** (-1.5))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}

    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        # Validate
        val_loss = evaluate(model, val_loader, criterion, device)

        # Calculate accuracy on subset
        val_accuracy = calculate_accuracy(model, val_loader, tokenizer, device, num_samples=50)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, 'checkpoints/best_reaction_model.pt')
            print("Saved best model")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    # Load best model
    checkpoint = torch.load('checkpoints/best_reaction_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])

    return model, history


def main():
    """Main training function."""
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create tokenizer
    print("\nInitializing tokenizer...")
    tokenizer = ReactionSMILESTokenizer()
    print(f"Vocabulary size: {len(tokenizer.vocab)}")

    # Create dataset
    print("\nCreating sample reaction dataset...")
    df = create_sample_reaction_dataset(n_samples=1000)
    reactions = df['reaction_smiles'].tolist()

    print(f"Total reactions: {len(reactions)}")
    print(f"Example reaction: {reactions[0]}")

    # Create PyTorch dataset
    dataset = ReactionDataset(reactions, tokenizer, max_length=200)
    print(f"Valid reactions: {len(dataset)}")

    # Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Create model
    print("\nInitializing Transformer model...")
    model = ReactionTransformer(
        vocab_size=len(tokenizer.vocab),
        d_model=256,
        nhead=8,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        max_length=200
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Train model
    print("\n" + "="*60)
    print("Training Reaction Transformer")
    print("="*60)

    model, history = train_model(
        model, train_loader, val_loader, tokenizer, device,
        num_epochs=30, learning_rate=0.0001, warmup_steps=4000
    )

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)

    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'tokenizer_vocab': tokenizer.vocab,
    }, 'checkpoints/reaction_model_final.pt')
    print("\nFinal model saved to checkpoints/reaction_model_final.pt")


if __name__ == "__main__":
    main()
