"""
Neural network models for molecular property prediction.
Includes GNN and Transformer-based architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Batch


class MoleculeGNN(nn.Module):
    """
    Graph Neural Network for molecular property prediction.
    Uses Graph Convolutional layers to learn from molecular structure.
    """

    def __init__(self, node_feature_dim: int = 20, edge_feature_dim: int = 4,
                 hidden_dim: int = 128, num_layers: int = 3, output_dim: int = 1,
                 dropout: float = 0.2, use_attention: bool = False):
        """
        Initialize GNN model.

        Args:
            node_feature_dim: Dimension of atom features
            edge_feature_dim: Dimension of bond features
            hidden_dim: Hidden layer dimension
            num_layers: Number of GNN layers
            output_dim: Output dimension (number of properties to predict)
            dropout: Dropout rate
            use_attention: Whether to use Graph Attention layers
        """
        super(MoleculeGNN, self).__init__()

        self.num_layers = num_layers
        self.use_attention = use_attention

        # Input projection
        self.input_proj = nn.Linear(node_feature_dim, hidden_dim)

        # GNN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for i in range(num_layers):
            if use_attention:
                self.convs.append(GATConv(hidden_dim, hidden_dim, heads=4, concat=False))
            else:
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # Output layers
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, data):
        """
        Forward pass.

        Args:
            data: PyTorch Geometric Batch object

        Returns:
            Property predictions
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Input projection
        x = self.input_proj(x)
        x = F.relu(x)

        # GNN layers
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)

        # Global pooling
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        x = torch.cat([x_mean, x_max], dim=1)

        # Output
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class SMILESTransformer(nn.Module):
    """
    Transformer model for SMILES-based molecular property prediction.
    Treats SMILES as a sequence and uses self-attention.
    """

    def __init__(self, vocab_size: int = 100, embedding_dim: int = 128,
                 num_heads: int = 8, num_layers: int = 4, hidden_dim: int = 512,
                 output_dim: int = 1, max_length: int = 200, dropout: float = 0.1):
        """
        Initialize SMILES Transformer.

        Args:
            vocab_size: Size of SMILES vocabulary
            embedding_dim: Dimension of token embeddings
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            hidden_dim: Dimension of feedforward network
            output_dim: Output dimension
            max_length: Maximum SMILES length
            dropout: Dropout rate
        """
        super(SMILESTransformer, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_encoding = nn.Parameter(torch.randn(max_length, embedding_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        """
        Forward pass.

        Args:
            x: Tokenized SMILES sequences [batch_size, seq_length]
            attention_mask: Attention mask for padding

        Returns:
            Property predictions
        """
        # Embedding and positional encoding
        seq_length = x.size(1)
        x = self.embedding(x)
        x = x + self.pos_encoding[:seq_length, :].unsqueeze(0)

        # Transformer encoding
        if attention_mask is not None:
            x = self.transformer(x, src_key_padding_mask=~attention_mask.bool())
        else:
            x = self.transformer(x)

        # Global average pooling
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(x.size())
            sum_embeddings = torch.sum(x * mask_expanded, dim=1)
            sum_mask = mask_expanded.sum(dim=1)
            x = sum_embeddings / sum_mask.clamp(min=1e-9)
        else:
            x = x.mean(dim=1)

        # Output
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class SMILESTokenizer:
    """Simple SMILES tokenizer based on characters."""

    def __init__(self):
        # Common SMILES characters
        self.vocab = ['<PAD>', '<UNK>', 'C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br',
                      'c', 'n', 'o', 's', '(', ')', '[', ']', '=', '#',
                      '1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
                      '+', '-', 'H', '@', '/', '\\']

        self.char_to_idx = {char: idx for idx, char in enumerate(self.vocab)}
        self.idx_to_char = {idx: char for idx, char in enumerate(self.vocab)}

    def encode(self, smiles: str, max_length: int = 200) -> torch.Tensor:
        """
        Encode SMILES string to token indices.

        Args:
            smiles: SMILES string
            max_length: Maximum sequence length

        Returns:
            Tensor of token indices
        """
        # Simple character-based tokenization
        tokens = []
        i = 0
        while i < len(smiles) and len(tokens) < max_length:
            # Check for two-character tokens
            if i + 1 < len(smiles):
                two_char = smiles[i:i+2]
                if two_char in self.char_to_idx:
                    tokens.append(self.char_to_idx[two_char])
                    i += 2
                    continue

            # Single character token
            char = smiles[i]
            if char in self.char_to_idx:
                tokens.append(self.char_to_idx[char])
            else:
                tokens.append(self.char_to_idx['<UNK>'])
            i += 1

        # Padding
        while len(tokens) < max_length:
            tokens.append(self.char_to_idx['<PAD>'])

        return torch.tensor(tokens, dtype=torch.long)

    def encode_batch(self, smiles_list: list, max_length: int = 200) -> torch.Tensor:
        """Encode a batch of SMILES strings."""
        return torch.stack([self.encode(smiles, max_length) for smiles in smiles_list])

    def decode(self, tokens: torch.Tensor) -> str:
        """Decode token indices back to SMILES string."""
        chars = []
        for idx in tokens:
            idx = idx.item() if torch.is_tensor(idx) else idx
            if idx in self.idx_to_char and self.idx_to_char[idx] != '<PAD>':
                chars.append(self.idx_to_char[idx])
        return ''.join(chars)


class HybridModel(nn.Module):
    """
    Hybrid model combining GNN and descriptor-based features.
    """

    def __init__(self, gnn_hidden_dim: int = 128, descriptor_dim: int = 7,
                 output_dim: int = 1):
        """
        Initialize hybrid model.

        Args:
            gnn_hidden_dim: Hidden dimension of GNN
            descriptor_dim: Number of molecular descriptors
            output_dim: Output dimension
        """
        super(HybridModel, self).__init__()

        self.gnn = MoleculeGNN(hidden_dim=gnn_hidden_dim, output_dim=gnn_hidden_dim)

        # Descriptor processing
        self.descriptor_fc = nn.Sequential(
            nn.Linear(descriptor_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        # Combined prediction
        self.output_fc = nn.Sequential(
            nn.Linear(gnn_hidden_dim + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim)
        )

    def forward(self, graph_data, descriptors):
        """
        Forward pass.

        Args:
            graph_data: PyTorch Geometric data
            descriptors: Molecular descriptors tensor

        Returns:
            Property predictions
        """
        # GNN features
        gnn_output = self.gnn(graph_data)

        # Descriptor features
        desc_output = self.descriptor_fc(descriptors)

        # Combine
        combined = torch.cat([gnn_output, desc_output], dim=1)
        output = self.output_fc(combined)

        return output
