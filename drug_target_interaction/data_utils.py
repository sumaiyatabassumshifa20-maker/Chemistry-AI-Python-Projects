"""
Data utilities for drug-target interaction prediction.
Handles molecule and protein sequence processing.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from typing import List, Tuple, Optional, Dict
from collections import Counter


class ProteinFeaturizer:
    """Convert protein sequences to feature representations."""

    def __init__(self):
        # Standard amino acids
        self.amino_acids = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L',
                           'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y', 'X']
        self.aa_to_idx = {aa: idx for idx, aa in enumerate(self.amino_acids)}
        self.idx_to_aa = {idx: aa for idx, aa in enumerate(self.amino_acids)}

        # Amino acid properties (normalized)
        self.aa_properties = self._get_aa_properties()

    def _get_aa_properties(self) -> Dict[str, np.ndarray]:
        """Get physicochemical properties for each amino acid."""
        # Properties: [hydrophobicity, charge, polarity, size, aromaticity]
        properties = {
            'A': [1.8, 0, 0, 0.5, 0],
            'C': [2.5, 0, 0, 0.6, 0],
            'D': [-3.5, -1, 1, 0.6, 0],
            'E': [-3.5, -1, 1, 0.7, 0],
            'F': [2.8, 0, 0, 0.9, 1],
            'G': [-0.4, 0, 0, 0.3, 0],
            'H': [-3.2, 0.5, 1, 0.8, 1],
            'I': [4.5, 0, 0, 0.7, 0],
            'K': [-3.9, 1, 1, 0.8, 0],
            'L': [3.8, 0, 0, 0.7, 0],
            'M': [1.9, 0, 0, 0.7, 0],
            'N': [-3.5, 0, 1, 0.6, 0],
            'P': [-1.6, 0, 0, 0.6, 0],
            'Q': [-3.5, 0, 1, 0.7, 0],
            'R': [-4.5, 1, 1, 0.9, 0],
            'S': [-0.8, 0, 1, 0.5, 0],
            'T': [-0.7, 0, 1, 0.6, 0],
            'V': [4.2, 0, 0, 0.6, 0],
            'W': [-0.9, 0, 0, 1.0, 1],
            'Y': [-1.3, 0, 1, 0.9, 1],
            'X': [0, 0, 0, 0.5, 0]  # Unknown
        }

        # Normalize properties
        for aa in properties:
            properties[aa] = np.array(properties[aa])

        return properties

    def sequence_to_indices(self, sequence: str, max_length: int = 1000) -> torch.Tensor:
        """
        Convert protein sequence to indices.

        Args:
            sequence: Amino acid sequence
            max_length: Maximum sequence length

        Returns:
            Tensor of amino acid indices
        """
        indices = []
        for aa in sequence[:max_length]:
            if aa in self.aa_to_idx:
                indices.append(self.aa_to_idx[aa])
            else:
                indices.append(self.aa_to_idx['X'])  # Unknown

        # Padding
        while len(indices) < max_length:
            indices.append(0)  # Padding with Alanine

        return torch.tensor(indices, dtype=torch.long)

    def sequence_to_features(self, sequence: str, max_length: int = 1000) -> torch.Tensor:
        """
        Convert protein sequence to feature matrix.

        Args:
            sequence: Amino acid sequence
            max_length: Maximum sequence length

        Returns:
            Feature tensor [max_length, feature_dim]
        """
        features = []
        for aa in sequence[:max_length]:
            if aa in self.aa_properties:
                features.append(self.aa_properties[aa])
            else:
                features.append(self.aa_properties['X'])

        # Padding
        while len(features) < max_length:
            features.append(np.zeros(5))

        return torch.tensor(features, dtype=torch.float)

    def compute_composition(self, sequence: str) -> np.ndarray:
        """
        Compute amino acid composition.

        Args:
            sequence: Amino acid sequence

        Returns:
            Composition vector (21-dimensional)
        """
        counts = Counter(sequence)
        total = len(sequence)
        composition = np.zeros(len(self.amino_acids))

        for aa in counts:
            if aa in self.aa_to_idx:
                composition[self.aa_to_idx[aa]] = counts[aa] / total

        return composition


class DrugTargetDataset:
    """Dataset for drug-target interaction."""

    def __init__(self):
        self.protein_featurizer = ProteinFeaturizer()

    def create_sample_dataset(self, n_samples: int = 200) -> pd.DataFrame:
        """
        Create sample drug-target interaction dataset.

        Args:
            n_samples: Number of samples

        Returns:
            DataFrame with drug SMILES, target sequences, and labels
        """
        # Sample drug SMILES
        drug_smiles = [
            'CCO', 'CC(=O)O', 'c1ccccc1', 'CCN', 'CC(C)O',
            'c1ccc(O)cc1', 'CC(=O)N', 'CCCC', 'c1ccncc1', 'CC(C)C',
            'c1ccc(N)cc1', 'CC(C)(C)O', 'c1cc(Cl)ccc1', 'CCc1ccccc1',
            'c1ccc(C)cc1', 'CC(N)C(=O)O', 'CCOCC', 'c1ccccc1O'
        ]

        # Sample protein sequences (simplified)
        protein_sequences = [
            'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK',
            'MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNT',
            'MGSSHHHHHHSSGLVPRGSHMRGPNPTAASLEASAGPFTVRSFTVSRPSGYGAG',
            'MTMDKSELVQKAKLAEQAERYDDMAAAMKAVTEQGHELSNEERNLLSVAYKNVI',
            'MKKLKKHPDFPKKPLTPYFRFFMEKRAKYAKLHPEMSNLDLTKILSKKYKELPE'
        ]

        data = []
        for i in range(n_samples):
            drug = drug_smiles[i % len(drug_smiles)]
            protein = protein_sequences[i % len(protein_sequences)]

            # Generate synthetic interaction label
            # In reality, this would be experimental data
            mol = Chem.MolFromSmiles(drug)
            if mol is not None:
                # Simple heuristic for demo purposes
                mol_weight = AllChem.Descriptors.MolWt(mol)
                protein_len = len(protein)
                # Synthetic label based on simple features
                score = (mol_weight / 200 + protein_len / 100) % 2
                label = 1 if score > 1 else 0
            else:
                label = 0

            data.append({
                'drug_smiles': drug,
                'target_sequence': protein,
                'interaction': label
            })

        return pd.DataFrame(data)

    def load_from_csv(self, csv_path: str,
                     drug_col: str = 'drug_smiles',
                     target_col: str = 'target_sequence',
                     label_col: str = 'interaction') -> Tuple[List[str], List[str], np.ndarray]:
        """
        Load drug-target dataset from CSV.

        Args:
            csv_path: Path to CSV file
            drug_col: Column name for drug SMILES
            target_col: Column name for protein sequences
            label_col: Column name for interaction labels

        Returns:
            Tuple of (drug_smiles_list, protein_sequences_list, labels)
        """
        df = pd.read_csv(csv_path)
        drugs = df[drug_col].tolist()
        targets = df[target_col].tolist()
        labels = df[label_col].values

        return drugs, targets, labels


def create_drug_fingerprint(smiles: str, radius: int = 2, n_bits: int = 1024) -> Optional[np.ndarray]:
    """
    Create molecular fingerprint for drug.

    Args:
        smiles: SMILES string
        radius: Fingerprint radius
        n_bits: Number of bits

    Returns:
        Fingerprint array
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(fp)


class DrugTargetPairDataset(torch.utils.data.Dataset):
    """PyTorch dataset for drug-target pairs."""

    def __init__(self, drug_smiles: List[str], protein_sequences: List[str],
                 labels: np.ndarray, drug_encoding: str = 'fingerprint',
                 max_protein_length: int = 1000):
        """
        Initialize dataset.

        Args:
            drug_smiles: List of drug SMILES
            protein_sequences: List of protein sequences
            labels: Interaction labels
            drug_encoding: How to encode drugs ('fingerprint' or 'graph')
            max_protein_length: Maximum protein sequence length
        """
        self.drug_smiles = drug_smiles
        self.protein_sequences = protein_sequences
        self.labels = labels
        self.drug_encoding = drug_encoding
        self.max_protein_length = max_protein_length

        self.protein_featurizer = ProteinFeaturizer()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        drug = self.drug_smiles[idx]
        protein = self.protein_sequences[idx]
        label = self.labels[idx]

        # Encode drug
        if self.drug_encoding == 'fingerprint':
            drug_feat = create_drug_fingerprint(drug)
            if drug_feat is None:
                drug_feat = np.zeros(1024)
            drug_feat = torch.tensor(drug_feat, dtype=torch.float)
        else:
            raise NotImplementedError("Only fingerprint encoding supported in this dataset")

        # Encode protein
        protein_feat = self.protein_featurizer.sequence_to_indices(
            protein, self.max_protein_length
        )

        label_tensor = torch.tensor(label, dtype=torch.float)

        return drug_feat, protein_feat, label_tensor
