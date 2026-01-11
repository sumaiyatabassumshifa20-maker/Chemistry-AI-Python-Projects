"""
Data utilities for reaction outcome prediction.
Handles reaction SMILES parsing and dataset creation.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from typing import List, Tuple, Optional, Dict
import re


class ReactionSMILESTokenizer:
    """Tokenizer for reaction SMILES strings."""

    def __init__(self):
        # Extended vocabulary for reaction SMILES
        self.special_tokens = ['<PAD>', '<SOS>', '<EOS>', '<UNK>', '<SEP>']
        self.atom_tokens = ['C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I',
                           'c', 'n', 'o', 's', 'B', 'Si', 'Se']
        self.structure_tokens = ['(', ')', '[', ']', '=', '#', '/', '\\', '@',
                                '+', '-', '1', '2', '3', '4', '5', '6', '7', '8', '9', '0']
        self.reaction_tokens = ['>>', '.']  # Reaction arrow and molecule separator

        self.vocab = self.special_tokens + self.atom_tokens + self.structure_tokens + self.reaction_tokens

        self.token_to_idx = {token: idx for idx, token in enumerate(self.vocab)}
        self.idx_to_token = {idx: token for idx, token in enumerate(self.vocab)}

        self.pad_token_id = self.token_to_idx['<PAD>']
        self.sos_token_id = self.token_to_idx['<SOS>']
        self.eos_token_id = self.token_to_idx['<EOS>']
        self.unk_token_id = self.token_to_idx['<UNK>']

    def tokenize(self, smiles: str) -> List[str]:
        """
        Tokenize SMILES string into tokens.

        Args:
            smiles: SMILES string

        Returns:
            List of tokens
        """
        tokens = []
        i = 0
        while i < len(smiles):
            # Try two-character tokens first
            if i + 1 < len(smiles):
                two_char = smiles[i:i+2]
                if two_char in self.token_to_idx:
                    tokens.append(two_char)
                    i += 2
                    continue

            # Single character token
            char = smiles[i]
            if char in self.token_to_idx:
                tokens.append(char)
            else:
                tokens.append('<UNK>')
            i += 1

        return tokens

    def encode(self, smiles: str, max_length: int = 200, add_special_tokens: bool = True) -> List[int]:
        """
        Encode SMILES string to token IDs.

        Args:
            smiles: SMILES string
            max_length: Maximum sequence length
            add_special_tokens: Whether to add SOS/EOS tokens

        Returns:
            List of token IDs
        """
        tokens = self.tokenize(smiles)

        if add_special_tokens:
            tokens = ['<SOS>'] + tokens + ['<EOS>']

        # Convert to IDs
        token_ids = [self.token_to_idx.get(token, self.unk_token_id) for token in tokens]

        # Truncate or pad
        if len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
        else:
            token_ids = token_ids + [self.pad_token_id] * (max_length - len(token_ids))

        return token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to SMILES string.

        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens

        Returns:
            SMILES string
        """
        tokens = []
        for idx in token_ids:
            if idx in self.idx_to_token:
                token = self.idx_to_token[idx]
                if skip_special_tokens and token in self.special_tokens:
                    if token == '<EOS>':
                        break
                    continue
                tokens.append(token)

        return ''.join(tokens)


class ReactionDataProcessor:
    """Process reaction data for model training."""

    def __init__(self, tokenizer: ReactionSMILESTokenizer):
        self.tokenizer = tokenizer

    def parse_reaction_smiles(self, reaction_smiles: str) -> Tuple[str, str]:
        """
        Parse reaction SMILES into reactants and products.

        Args:
            reaction_smiles: Reaction SMILES in format "reactants>>products"

        Returns:
            Tuple of (reactants, products)
        """
        parts = reaction_smiles.split('>>')
        if len(parts) != 2:
            raise ValueError(f"Invalid reaction SMILES: {reaction_smiles}")

        reactants = parts[0]
        products = parts[1]

        return reactants, products

    def validate_smiles(self, smiles: str) -> bool:
        """Check if SMILES is valid."""
        # Handle multiple molecules separated by '.'
        molecules = smiles.split('.')
        for mol_smiles in molecules:
            mol = Chem.MolFromSmiles(mol_smiles)
            if mol is None:
                return False
        return True

    def canonicalize_smiles(self, smiles: str) -> Optional[str]:
        """Convert SMILES to canonical form."""
        molecules = smiles.split('.')
        canonical_mols = []

        for mol_smiles in molecules:
            mol = Chem.MolFromSmiles(mol_smiles)
            if mol is None:
                return None
            canonical_mols.append(Chem.MolToSmiles(mol, canonical=True))

        return '.'.join(sorted(canonical_mols))


def create_sample_reaction_dataset(n_samples: int = 500) -> pd.DataFrame:
    """
    Create sample reaction dataset.

    Args:
        n_samples: Number of samples

    Returns:
        DataFrame with reactions
    """
    # Common organic reactions (simplified)
    reactions = [
        # Esterification
        ('CCO.CC(=O)O', 'CCOC(=O)C'),
        ('CO.C(=O)O', 'COC=O'),

        # Amide formation
        ('CCN.CC(=O)O', 'CCNC(=O)C'),
        ('CN.C(=O)O', 'CNC=O'),

        # Nucleophilic substitution
        ('CCCl.O', 'CCO'),
        ('CCBr.N', 'CCN'),

        # Addition reactions
        ('C=C.Cl', 'CCCl'),
        ('C=C.Br', 'CCBr'),

        # Oxidation
        ('CCO', 'CC=O'),
        ('CO', 'C=O'),

        # Reduction
        ('CC=O', 'CCO'),
        ('C=O', 'CO'),

        # Hydrolysis
        ('CCOC(=O)C', 'CCO.CC(=O)O'),
        ('COC=O', 'CO.C(=O)O'),

        # Aromatic substitution
        ('c1ccccc1.Cl', 'c1ccc(Cl)cc1'),
        ('c1ccccc1.Br', 'c1ccc(Br)cc1'),
    ]

    data = []
    for i in range(n_samples):
        reactants, products = reactions[i % len(reactions)]
        reaction_smiles = f"{reactants}>>{products}"

        data.append({
            'reactants': reactants,
            'products': products,
            'reaction_smiles': reaction_smiles
        })

    return pd.DataFrame(data)


class ReactionDataset(torch.utils.data.Dataset):
    """PyTorch dataset for reactions."""

    def __init__(self, reactions: List[str], tokenizer: ReactionSMILESTokenizer,
                 max_length: int = 200):
        """
        Initialize dataset.

        Args:
            reactions: List of reaction SMILES
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
        """
        self.reactions = reactions
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.processor = ReactionDataProcessor(tokenizer)

        # Pre-process reactions
        self.valid_reactions = []
        for reaction in reactions:
            try:
                reactants, products = self.processor.parse_reaction_smiles(reaction)
                if (self.processor.validate_smiles(reactants) and
                    self.processor.validate_smiles(products)):
                    self.valid_reactions.append((reactants, products))
            except:
                continue

    def __len__(self):
        return len(self.valid_reactions)

    def __getitem__(self, idx):
        reactants, products = self.valid_reactions[idx]

        # Encode reactants (source)
        src_ids = self.tokenizer.encode(reactants, self.max_length, add_special_tokens=True)
        src_tensor = torch.tensor(src_ids, dtype=torch.long)

        # Encode products (target)
        tgt_ids = self.tokenizer.encode(products, self.max_length, add_special_tokens=True)
        tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long)

        # Create attention masks
        src_mask = (src_tensor != self.tokenizer.pad_token_id).float()
        tgt_mask = (tgt_tensor != self.tokenizer.pad_token_id).float()

        return {
            'src': src_tensor,
            'tgt': tgt_tensor,
            'src_mask': src_mask,
            'tgt_mask': tgt_mask,
            'reactants': reactants,
            'products': products
        }


def load_reaction_dataset(csv_path: str,
                         reaction_col: str = 'reaction_smiles') -> List[str]:
    """
    Load reaction dataset from CSV.

    Args:
        csv_path: Path to CSV file
        reaction_col: Column name for reaction SMILES

    Returns:
        List of reaction SMILES
    """
    df = pd.read_csv(csv_path)
    reactions = df[reaction_col].tolist()
    return reactions
