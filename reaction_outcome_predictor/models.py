"""
Transformer models for reaction outcome prediction.
Implements sequence-to-sequence architecture for SMILES translation.
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class ReactionTransformer(nn.Module):
    """
    Transformer model for reaction outcome prediction.
    Seq2Seq architecture: Reactants -> Products
    """

    def __init__(self, vocab_size: int, d_model: int = 512, nhead: int = 8,
                 num_encoder_layers: int = 6, num_decoder_layers: int = 6,
                 dim_feedforward: int = 2048, dropout: float = 0.1,
                 max_length: int = 200):
        """
        Initialize model.

        Args:
            vocab_size: Size of token vocabulary
            d_model: Embedding dimension
            nhead: Number of attention heads
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
            max_length: Maximum sequence length
        """
        super(ReactionTransformer, self).__init__()

        self.d_model = d_model
        self.vocab_size = vocab_size

        # Embedding layers
        self.src_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tgt_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_length, dropout)

        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        # Output projection
        self.output_proj = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        initrange = 0.1
        self.src_embedding.weight.data.uniform_(-initrange, initrange)
        self.tgt_embedding.weight.data.uniform_(-initrange, initrange)
        self.output_proj.bias.data.zero_()
        self.output_proj.weight.data.uniform_(-initrange, initrange)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Forward pass.

        Args:
            src: Source sequences (reactants) [batch, src_len]
            tgt: Target sequences (products) [batch, tgt_len]
            src_mask: Source padding mask
            tgt_mask: Target padding mask

        Returns:
            Logits over vocabulary [batch, tgt_len, vocab_size]
        """
        # Embed and add positional encoding
        src_emb = self.src_embedding(src) * math.sqrt(self.d_model)
        tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model)

        src_emb = self.pos_encoder(src_emb)
        tgt_emb = self.pos_encoder(tgt_emb)

        # Create causal mask for decoder
        tgt_len = tgt.size(1)
        causal_mask = self.transformer.generate_square_subsequent_mask(tgt_len).to(tgt.device)

        # Create padding masks
        src_padding_mask = (src == 0) if src_mask is None else (src_mask == 0)
        tgt_padding_mask = (tgt == 0) if tgt_mask is None else (tgt_mask == 0)

        # Transformer forward pass
        output = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=causal_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask
        )

        # Project to vocabulary
        logits = self.output_proj(output)

        return logits

    def encode(self, src, src_mask=None):
        """
        Encode source sequence.

        Args:
            src: Source sequences [batch, src_len]
            src_mask: Source padding mask

        Returns:
            Encoder memory
        """
        src_emb = self.src_embedding(src) * math.sqrt(self.d_model)
        src_emb = self.pos_encoder(src_emb)

        src_padding_mask = (src == 0) if src_mask is None else (src_mask == 0)

        # Use only the encoder
        memory = src_emb
        for layer in self.transformer.encoder.layers:
            memory = layer(memory, src_key_padding_mask=src_padding_mask)

        return memory

    def decode(self, tgt, memory, tgt_mask=None, memory_mask=None):
        """
        Decode target sequence given encoder memory.

        Args:
            tgt: Target sequences [batch, tgt_len]
            memory: Encoder memory
            tgt_mask: Target padding mask
            memory_mask: Memory padding mask

        Returns:
            Logits over vocabulary
        """
        tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoder(tgt_emb)

        tgt_len = tgt.size(1)
        causal_mask = self.transformer.generate_square_subsequent_mask(tgt_len).to(tgt.device)

        tgt_padding_mask = (tgt == 0) if tgt_mask is None else (tgt_mask == 0)
        memory_padding_mask = None if memory_mask is None else (memory_mask == 0)

        # Use only the decoder
        output = tgt_emb
        for layer in self.transformer.decoder.layers:
            output = layer(
                output,
                memory,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=tgt_padding_mask,
                memory_key_padding_mask=memory_padding_mask
            )

        logits = self.output_proj(output)
        return logits


class ReactionPredictor:
    """Wrapper for reaction prediction with beam search."""

    def __init__(self, model, tokenizer, device='cpu'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(device)
        self.model.eval()

    def predict(self, reactants_smiles: str, max_length: int = 200,
                beam_size: int = 5, temperature: float = 1.0) -> list:
        """
        Predict reaction products using beam search.

        Args:
            reactants_smiles: SMILES of reactants
            max_length: Maximum product length
            beam_size: Beam search width
            temperature: Sampling temperature

        Returns:
            List of (product_smiles, score) tuples
        """
        self.model.eval()

        # Encode reactants
        src_ids = self.tokenizer.encode(reactants_smiles, max_length, add_special_tokens=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long).to(self.device)

        with torch.no_grad():
            # Encode source
            memory = self.model.encode(src_tensor)

            # Initialize beam
            beams = [(torch.tensor([[self.tokenizer.sos_token_id]], dtype=torch.long).to(self.device),
                     0.0)]  # (sequence, score)

            completed = []

            for _ in range(max_length):
                all_candidates = []

                for seq, score in beams:
                    if seq[0, -1].item() == self.tokenizer.eos_token_id:
                        completed.append((seq, score))
                        continue

                    # Decode one step
                    logits = self.model.decode(seq, memory)
                    logits = logits[:, -1, :] / temperature
                    probs = torch.softmax(logits, dim=-1)

                    # Get top-k tokens
                    topk_probs, topk_indices = torch.topk(probs, beam_size)

                    for i in range(beam_size):
                        token = topk_indices[0, i].unsqueeze(0).unsqueeze(0)
                        token_score = torch.log(topk_probs[0, i]).item()

                        new_seq = torch.cat([seq, token], dim=1)
                        new_score = score + token_score

                        all_candidates.append((new_seq, new_score))

                # Select top beams
                all_candidates.sort(key=lambda x: x[1], reverse=True)
                beams = all_candidates[:beam_size]

                if len(completed) >= beam_size:
                    break

            # Add remaining beams to completed
            completed.extend(beams)
            completed.sort(key=lambda x: x[1], reverse=True)

            # Decode sequences
            results = []
            seen = set()
            for seq, score in completed[:beam_size]:
                product_ids = seq[0].cpu().tolist()
                product_smiles = self.tokenizer.decode(product_ids, skip_special_tokens=True)

                # Remove duplicates
                if product_smiles not in seen:
                    results.append((product_smiles, score))
                    seen.add(product_smiles)

        return results

    def predict_greedy(self, reactants_smiles: str, max_length: int = 200) -> str:
        """
        Predict using greedy decoding (faster but less accurate).

        Args:
            reactants_smiles: SMILES of reactants
            max_length: Maximum product length

        Returns:
            Product SMILES string
        """
        self.model.eval()

        # Encode reactants
        src_ids = self.tokenizer.encode(reactants_smiles, max_length, add_special_tokens=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long).to(self.device)

        with torch.no_grad():
            # Encode source
            memory = self.model.encode(src_tensor)

            # Decode greedily
            tgt = torch.tensor([[self.tokenizer.sos_token_id]], dtype=torch.long).to(self.device)

            for _ in range(max_length):
                logits = self.model.decode(tgt, memory)
                next_token = logits[:, -1, :].argmax(dim=-1).unsqueeze(1)

                tgt = torch.cat([tgt, next_token], dim=1)

                if next_token.item() == self.tokenizer.eos_token_id:
                    break

            # Decode
            product_ids = tgt[0].cpu().tolist()
            product_smiles = self.tokenizer.decode(product_ids, skip_special_tokens=True)

        return product_smiles
