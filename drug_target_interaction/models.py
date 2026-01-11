"""
Models for drug-target interaction prediction.
Implements multimodal architectures combining drug and protein representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DrugTargetCNN(nn.Module):
    """
    CNN-based drug-target interaction predictor.
    Uses 1D convolutions for protein sequences and fully-connected layers for drugs.
    """

    def __init__(self, drug_dim: int = 1024, protein_vocab_size: int = 21,
                 protein_embed_dim: int = 128, protein_max_length: int = 1000,
                 hidden_dim: int = 256, dropout: float = 0.2):
        """
        Initialize model.

        Args:
            drug_dim: Dimension of drug fingerprint
            protein_vocab_size: Size of amino acid vocabulary
            protein_embed_dim: Protein embedding dimension
            protein_max_length: Maximum protein sequence length
            hidden_dim: Hidden layer dimension
            dropout: Dropout rate
        """
        super(DrugTargetCNN, self).__init__()

        # Drug pathway
        self.drug_fc = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Protein pathway
        self.protein_embedding = nn.Embedding(protein_vocab_size, protein_embed_dim, padding_idx=0)

        self.protein_conv1 = nn.Conv1d(protein_embed_dim, 64, kernel_size=3, padding=1)
        self.protein_conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.protein_conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)

        self.protein_pool = nn.AdaptiveMaxPool1d(1)

        self.protein_fc = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Combined pathway
        self.combined_fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, drug, protein):
        """
        Forward pass.

        Args:
            drug: Drug fingerprint [batch_size, drug_dim]
            protein: Protein sequence indices [batch_size, seq_length]

        Returns:
            Interaction probability
        """
        # Drug encoding
        drug_encoded = self.drug_fc(drug)

        # Protein encoding
        protein_embed = self.protein_embedding(protein)  # [batch, seq_len, embed_dim]
        protein_embed = protein_embed.transpose(1, 2)  # [batch, embed_dim, seq_len]

        protein_conv = F.relu(self.protein_conv1(protein_embed))
        protein_conv = F.relu(self.protein_conv2(protein_conv))
        protein_conv = F.relu(self.protein_conv3(protein_conv))

        protein_pooled = self.protein_pool(protein_conv).squeeze(-1)
        protein_encoded = self.protein_fc(protein_pooled)

        # Combine
        combined = torch.cat([drug_encoded, protein_encoded], dim=1)
        output = self.combined_fc(combined)

        return torch.sigmoid(output)


class DrugTargetTransformer(nn.Module):
    """
    Transformer-based drug-target interaction predictor.
    Uses cross-attention between drug and protein representations.
    """

    def __init__(self, drug_dim: int = 1024, protein_vocab_size: int = 21,
                 embed_dim: int = 256, num_heads: int = 8, num_layers: int = 3,
                 hidden_dim: int = 512, dropout: float = 0.1):
        """
        Initialize model.

        Args:
            drug_dim: Dimension of drug fingerprint
            protein_vocab_size: Size of amino acid vocabulary
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            hidden_dim: Hidden dimension for FFN
            dropout: Dropout rate
        """
        super(DrugTargetTransformer, self).__init__()

        # Drug encoding
        self.drug_proj = nn.Sequential(
            nn.Linear(drug_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Protein encoding
        self.protein_embedding = nn.Embedding(protein_vocab_size, embed_dim, padding_idx=0)

        # Transformer encoder for protein
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True
        )
        self.protein_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Cross-attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Output layers
        self.output_fc = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(self, drug, protein):
        """
        Forward pass.

        Args:
            drug: Drug fingerprint [batch_size, drug_dim]
            protein: Protein sequence indices [batch_size, seq_length]

        Returns:
            Interaction probability
        """
        batch_size = drug.size(0)

        # Encode drug
        drug_encoded = self.drug_proj(drug).unsqueeze(1)  # [batch, 1, embed_dim]

        # Encode protein
        protein_embed = self.protein_embedding(protein)  # [batch, seq_len, embed_dim]

        # Create padding mask
        protein_mask = (protein == 0)

        # Protein encoding
        protein_encoded = self.protein_encoder(
            protein_embed,
            src_key_padding_mask=protein_mask
        )

        # Cross-attention: drug attends to protein
        attended_protein, _ = self.cross_attention(
            drug_encoded, protein_encoded, protein_encoded,
            key_padding_mask=protein_mask
        )
        attended_protein = attended_protein.squeeze(1)

        # Combine representations
        drug_repr = drug_encoded.squeeze(1)
        combined = torch.cat([drug_repr, attended_protein], dim=1)

        # Predict interaction
        output = self.output_fc(combined)

        return torch.sigmoid(output)


class SiameseNetwork(nn.Module):
    """
    Siamese network for drug-target interaction.
    Learns embeddings in a shared space.
    """

    def __init__(self, drug_dim: int = 1024, protein_vocab_size: int = 21,
                 protein_embed_dim: int = 128, shared_dim: int = 256,
                 dropout: float = 0.2):
        """
        Initialize model.

        Args:
            drug_dim: Dimension of drug fingerprint
            protein_vocab_size: Size of amino acid vocabulary
            protein_embed_dim: Protein embedding dimension
            shared_dim: Dimension of shared embedding space
            dropout: Dropout rate
        """
        super(SiameseNetwork, self).__init__()

        # Drug encoder
        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, shared_dim),
            nn.ReLU()
        )

        # Protein encoder
        self.protein_embedding = nn.Embedding(protein_vocab_size, protein_embed_dim, padding_idx=0)
        self.protein_lstm = nn.LSTM(protein_embed_dim, 256, num_layers=2,
                                    batch_first=True, bidirectional=True, dropout=dropout)
        self.protein_encoder = nn.Sequential(
            nn.Linear(512, shared_dim),
            nn.ReLU()
        )

        # Interaction predictor
        self.interaction_fc = nn.Sequential(
            nn.Linear(shared_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(self, drug, protein):
        """
        Forward pass.

        Args:
            drug: Drug fingerprint [batch_size, drug_dim]
            protein: Protein sequence indices [batch_size, seq_length]

        Returns:
            Interaction probability
        """
        # Encode drug
        drug_embed = self.drug_encoder(drug)

        # Encode protein
        protein_seq = self.protein_embedding(protein)
        _, (h_n, _) = self.protein_lstm(protein_seq)
        # Concatenate forward and backward final hidden states
        protein_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        protein_embed = self.protein_encoder(protein_hidden)

        # Compute interaction
        combined = torch.cat([drug_embed, protein_embed], dim=1)
        output = self.interaction_fc(combined)

        return torch.sigmoid(output)

    def get_embeddings(self, drug=None, protein=None):
        """
        Get embeddings for drugs or proteins.

        Args:
            drug: Drug fingerprint (optional)
            protein: Protein sequence (optional)

        Returns:
            Embeddings in shared space
        """
        if drug is not None:
            return self.drug_encoder(drug)
        elif protein is not None:
            protein_seq = self.protein_embedding(protein)
            _, (h_n, _) = self.protein_lstm(protein_seq)
            protein_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
            return self.protein_encoder(protein_hidden)
        else:
            raise ValueError("Provide either drug or protein")


def get_model(model_type: str = 'cnn', **kwargs):
    """
    Factory function to get model by type.

    Args:
        model_type: Type of model ('cnn', 'transformer', or 'siamese')
        **kwargs: Model-specific arguments

    Returns:
        Model instance
    """
    if model_type == 'cnn':
        return DrugTargetCNN(**kwargs)
    elif model_type == 'transformer':
        return DrugTargetTransformer(**kwargs)
    elif model_type == 'siamese':
        return SiameseNetwork(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
