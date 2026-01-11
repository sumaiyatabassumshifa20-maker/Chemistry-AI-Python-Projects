"""
Data utilities for molecular property prediction.
Handles SMILES parsing, molecular graph creation, and feature extraction.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
import torch
from torch_geometric.data import Data
from typing import List, Tuple, Optional


class MoleculeFeaturizer:
    """Convert SMILES strings to molecular features and graphs."""

    def __init__(self):
        self.atom_features = ['C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'Other']
        self.max_atomic_num = 100

    def smiles_to_graph(self, smiles: str) -> Optional[Data]:
        """
        Convert SMILES string to PyTorch Geometric graph.

        Args:
            smiles: SMILES representation of molecule

        Returns:
            PyTorch Geometric Data object with node and edge features
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Node features (atoms)
        node_features = []
        for atom in mol.GetAtoms():
            features = self._get_atom_features(atom)
            node_features.append(features)

        x = torch.tensor(node_features, dtype=torch.float)

        # Edge indices (bonds)
        edge_indices = []
        edge_features = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            # Add both directions for undirected graph
            edge_indices.extend([[i, j], [j, i]])

            bond_feature = self._get_bond_features(bond)
            edge_features.extend([bond_feature, bond_feature])

        if len(edge_indices) == 0:
            # Single atom molecule
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 4), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t()
            edge_attr = torch.tensor(edge_features, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    def _get_atom_features(self, atom) -> List[float]:
        """Extract features from an atom."""
        features = []

        # Atomic number (one-hot encoded among common atoms)
        atom_type = atom.GetSymbol()
        features.extend([1 if atom_type == x else 0 for x in self.atom_features])

        # Degree
        features.append(atom.GetDegree())

        # Formal charge
        features.append(atom.GetFormalCharge())

        # Hybridization
        hybridization = atom.GetHybridization()
        hyb_features = [0] * 5  # SP, SP2, SP3, SP3D, SP3D2
        if hybridization == Chem.HybridizationType.SP:
            hyb_features[0] = 1
        elif hybridization == Chem.HybridizationType.SP2:
            hyb_features[1] = 1
        elif hybridization == Chem.HybridizationType.SP3:
            hyb_features[2] = 1
        elif hybridization == Chem.HybridizationType.SP3D:
            hyb_features[3] = 1
        elif hybridization == Chem.HybridizationType.SP3D2:
            hyb_features[4] = 1
        features.extend(hyb_features)

        # Aromaticity
        features.append(1 if atom.GetIsAromatic() else 0)

        # Number of hydrogens
        features.append(atom.GetTotalNumHs())

        return features

    def _get_bond_features(self, bond) -> List[float]:
        """Extract features from a bond."""
        bond_type = bond.GetBondType()
        features = [
            1 if bond_type == Chem.BondType.SINGLE else 0,
            1 if bond_type == Chem.BondType.DOUBLE else 0,
            1 if bond_type == Chem.BondType.TRIPLE else 0,
            1 if bond.GetIsAromatic() else 0
        ]
        return features

    def smiles_to_fingerprint(self, smiles: str, radius: int = 2, n_bits: int = 2048) -> Optional[np.ndarray]:
        """
        Generate Morgan fingerprint from SMILES.

        Args:
            smiles: SMILES representation
            radius: Fingerprint radius
            n_bits: Number of bits in fingerprint

        Returns:
            Binary fingerprint as numpy array
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp)

    def calculate_descriptors(self, smiles: str) -> Optional[np.ndarray]:
        """
        Calculate RDKit molecular descriptors.

        Args:
            smiles: SMILES representation

        Returns:
            Array of molecular descriptors
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        descriptors = []
        descriptors.append(Descriptors.MolWt(mol))
        descriptors.append(Descriptors.MolLogP(mol))
        descriptors.append(Descriptors.NumHDonors(mol))
        descriptors.append(Descriptors.NumHAcceptors(mol))
        descriptors.append(Descriptors.TPSA(mol))
        descriptors.append(Descriptors.NumRotatableBonds(mol))
        descriptors.append(Descriptors.NumAromaticRings(mol))

        return np.array(descriptors)


def load_molecule_dataset(csv_path: str, smiles_col: str = 'smiles',
                          target_col: str = 'target') -> Tuple[List[str], np.ndarray]:
    """
    Load molecule dataset from CSV file.

    Args:
        csv_path: Path to CSV file
        smiles_col: Name of column containing SMILES strings
        target_col: Name of column containing target values

    Returns:
        Tuple of (SMILES list, target array)
    """
    df = pd.read_csv(csv_path)
    smiles_list = df[smiles_col].tolist()
    targets = df[target_col].values

    return smiles_list, targets


def create_sample_dataset(n_samples: int = 100, save_path: Optional[str] = None) -> pd.DataFrame:
    """
    Create a sample dataset of molecules with random properties.

    Args:
        n_samples: Number of samples to generate
        save_path: Optional path to save CSV

    Returns:
        DataFrame with SMILES and properties
    """
    # Sample SMILES strings (simple organic molecules)
    sample_smiles = [
        'CCO', 'CC(=O)O', 'c1ccccc1', 'CCN', 'CC(C)O',
        'c1ccc(O)cc1', 'CC(=O)N', 'CCCC', 'c1ccncc1', 'CC(C)C',
        'CCO', 'CCOCC', 'c1ccccc1O', 'CC(N)C(=O)O', 'c1ccc(N)cc1',
        'CC(C)(C)O', 'c1cc(Cl)ccc1', 'CCc1ccccc1', 'CCCCN', 'c1ccc(C)cc1'
    ]

    data = []
    for i in range(n_samples):
        smiles = sample_smiles[i % len(sample_smiles)]
        mol = Chem.MolFromSmiles(smiles)

        if mol is not None:
            # Generate synthetic properties
            logp = Descriptors.MolLogP(mol) + np.random.randn() * 0.5
            solubility = -logp + np.random.randn() * 0.3
            toxicity = np.random.rand()

            data.append({
                'smiles': smiles,
                'logp': logp,
                'solubility': solubility,
                'toxicity': toxicity
            })

    df = pd.DataFrame(data)

    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Sample dataset saved to {save_path}")

    return df
