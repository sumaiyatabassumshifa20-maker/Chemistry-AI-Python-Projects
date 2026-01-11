"""
Prediction script for drug-target interaction.
"""

import torch
import numpy as np
from typing import Union, List, Tuple
from data_utils import create_drug_fingerprint, ProteinFeaturizer
from models import get_model


class DrugTargetPredictor:
    """Predictor for drug-target interactions."""

    def __init__(self, model_type: str = 'cnn', model_path: str = None, device: str = 'cpu'):
        """
        Initialize predictor.

        Args:
            model_type: Type of model ('cnn', 'transformer', or 'siamese')
            model_path: Path to saved model weights
            device: Device to run on
        """
        self.model_type = model_type
        self.device = torch.device(device)
        self.protein_featurizer = ProteinFeaturizer()

        # Initialize model
        if model_type == 'cnn':
            self.model = get_model('cnn', drug_dim=1024, protein_vocab_size=21, hidden_dim=256)
        elif model_type == 'transformer':
            self.model = get_model('transformer', drug_dim=1024, protein_vocab_size=21, embed_dim=256)
        elif model_type == 'siamese':
            self.model = get_model('siamese', drug_dim=1024, protein_vocab_size=21, shared_dim=256)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded model from {model_path}")

        self.model = self.model.to(self.device)
        self.model.eval()

    def predict(self, drug_smiles: Union[str, List[str]],
                protein_sequence: Union[str, List[str]]) -> np.ndarray:
        """
        Predict drug-target interactions.

        Args:
            drug_smiles: Drug SMILES string or list
            protein_sequence: Protein sequence or list

        Returns:
            Interaction probabilities
        """
        # Convert to lists
        if isinstance(drug_smiles, str):
            drug_smiles = [drug_smiles]
        if isinstance(protein_sequence, str):
            protein_sequence = [protein_sequence]

        # Handle broadcasting
        if len(drug_smiles) == 1 and len(protein_sequence) > 1:
            drug_smiles = drug_smiles * len(protein_sequence)
        elif len(protein_sequence) == 1 and len(drug_smiles) > 1:
            protein_sequence = protein_sequence * len(drug_smiles)

        if len(drug_smiles) != len(protein_sequence):
            raise ValueError("Number of drugs and proteins must match")

        predictions = []

        with torch.no_grad():
            for drug, protein in zip(drug_smiles, protein_sequence):
                # Encode drug
                drug_fp = create_drug_fingerprint(drug)
                if drug_fp is None:
                    predictions.append(0.0)
                    print(f"Warning: Could not parse SMILES: {drug}")
                    continue

                drug_tensor = torch.tensor(drug_fp, dtype=torch.float).unsqueeze(0).to(self.device)

                # Encode protein
                protein_tensor = self.protein_featurizer.sequence_to_indices(protein).unsqueeze(0).to(self.device)

                # Predict
                output = self.model(drug_tensor, protein_tensor)
                predictions.append(output.cpu().item())

        return np.array(predictions)

    def predict_batch(self, drug_smiles_list: List[str],
                     protein_sequences_list: List[str],
                     batch_size: int = 32) -> np.ndarray:
        """
        Predict interactions for multiple drug-target pairs in batches.

        Args:
            drug_smiles_list: List of drug SMILES
            protein_sequences_list: List of protein sequences
            batch_size: Batch size for prediction

        Returns:
            Interaction probabilities
        """
        if len(drug_smiles_list) != len(protein_sequences_list):
            raise ValueError("Number of drugs and proteins must match")

        all_predictions = []

        with torch.no_grad():
            for i in range(0, len(drug_smiles_list), batch_size):
                batch_drugs = drug_smiles_list[i:i+batch_size]
                batch_proteins = protein_sequences_list[i:i+batch_size]

                # Encode drugs
                drug_fps = []
                for drug in batch_drugs:
                    fp = create_drug_fingerprint(drug)
                    if fp is None:
                        fp = np.zeros(1024)
                    drug_fps.append(fp)

                drug_tensor = torch.tensor(drug_fps, dtype=torch.float).to(self.device)

                # Encode proteins
                protein_tensors = []
                for protein in batch_proteins:
                    protein_tensors.append(self.protein_featurizer.sequence_to_indices(protein))

                protein_tensor = torch.stack(protein_tensors).to(self.device)

                # Predict
                output = self.model(drug_tensor, protein_tensor)
                all_predictions.extend(output.cpu().numpy().flatten())

        return np.array(all_predictions)

    def find_best_targets(self, drug_smiles: str, protein_sequences: List[str],
                         top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find the top-k target proteins for a drug.

        Args:
            drug_smiles: Drug SMILES string
            protein_sequences: List of candidate protein sequences
            top_k: Number of top targets to return

        Returns:
            List of (protein_sequence, score) tuples
        """
        scores = self.predict(drug_smiles, protein_sequences)
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = [(protein_sequences[i], scores[i]) for i in top_indices]
        return results

    def find_best_drugs(self, drug_smiles_list: List[str], protein_sequence: str,
                       top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find the top-k drugs for a target protein.

        Args:
            drug_smiles_list: List of candidate drug SMILES
            protein_sequence: Target protein sequence
            top_k: Number of top drugs to return

        Returns:
            List of (drug_smiles, score) tuples
        """
        scores = self.predict(drug_smiles_list, protein_sequence)
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = [(drug_smiles_list[i], scores[i]) for i in top_indices]
        return results


def demo_predictions():
    """Demonstrate prediction functionality."""
    print("Drug-Target Interaction Prediction Demo")
    print("="*60)

    # Example drug-target pairs
    drugs = {
        'Aspirin': 'CC(=O)Oc1ccccc1C(=O)O',
        'Caffeine': 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',
        'Ibuprofen': 'CC(C)Cc1ccc(cc1)C(C)C(=O)O'
    }

    proteins = {
        'Kinase': 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK',
        'GPCR': 'MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNT',
        'Enzyme': 'MGSSHHHHHHSSGLVPRGSHMRGPNPTAASLEASAGPFTVRSFTVSRPSGYGAG'
    }

    print("\nExample Drugs:")
    for name, smiles in drugs.items():
        print(f"  {name}: {smiles}")

    print("\nExample Proteins:")
    for name, seq in proteins.items():
        print(f"  {name}: {seq[:50]}...")

    print("\n" + "="*60)
    print("NOTE: To use this predictor, first train models using train.py")
    print("="*60)

    # Example usage code
    example_code = """
# Example usage with trained model:
predictor = DrugTargetPredictor(
    model_type='cnn',
    model_path='checkpoints/cnn_model.pt',
    device='cuda' if torch.cuda.is_available() else 'cpu'
)

# Single prediction
drug = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
protein = 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK'
score = predictor.predict(drug, protein)
print(f"Interaction probability: {score[0]:.3f}")

# Find best targets for a drug
drug = 'CC(=O)Oc1ccccc1C(=O)O'
protein_list = [seq1, seq2, seq3, ...]
top_targets = predictor.find_best_targets(drug, protein_list, top_k=5)
for protein, score in top_targets:
    print(f"Protein: {protein[:30]}... Score: {score:.3f}")

# Batch prediction
drugs_list = ['CCO', 'c1ccccc1', 'CC(=O)O']
proteins_list = [prot1, prot2, prot3]
scores = predictor.predict_batch(drugs_list, proteins_list)
"""

    print(example_code)


if __name__ == "__main__":
    demo_predictions()
