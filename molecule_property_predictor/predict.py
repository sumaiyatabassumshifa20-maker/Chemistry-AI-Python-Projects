"""
Prediction script for molecular property prediction.
"""

import torch
import numpy as np
from typing import List, Union
from data_utils import MoleculeFeaturizer
from models import MoleculeGNN, SMILESTransformer, SMILESTokenizer


class MoleculePropertyPredictor:
    """Wrapper class for molecular property prediction."""

    def __init__(self, model_type: str = 'gnn', model_path: str = None, device: str = 'cpu'):
        """
        Initialize predictor.

        Args:
            model_type: Type of model ('gnn' or 'transformer')
            model_path: Path to saved model weights
            device: Device to run on
        """
        self.model_type = model_type
        self.device = torch.device(device)

        if model_type == 'gnn':
            self.model = MoleculeGNN(node_feature_dim=20, hidden_dim=128, num_layers=3, output_dim=1)
            self.featurizer = MoleculeFeaturizer()
        elif model_type == 'transformer':
            self.tokenizer = SMILESTokenizer()
            self.model = SMILESTransformer(vocab_size=len(self.tokenizer.vocab),
                                          embedding_dim=128, num_layers=4, output_dim=1)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded model from {model_path}")

        self.model = self.model.to(self.device)
        self.model.eval()

    def predict(self, smiles: Union[str, List[str]]) -> np.ndarray:
        """
        Predict molecular properties.

        Args:
            smiles: SMILES string or list of SMILES strings

        Returns:
            Predicted property values
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        predictions = []

        with torch.no_grad():
            if self.model_type == 'gnn':
                for s in smiles:
                    graph = self.featurizer.smiles_to_graph(s)
                    if graph is None:
                        predictions.append(np.nan)
                        print(f"Warning: Could not parse SMILES: {s}")
                        continue

                    graph = graph.to(self.device)
                    graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=self.device)
                    pred = self.model(graph)
                    predictions.append(pred.cpu().item())

            elif self.model_type == 'transformer':
                tokens = self.tokenizer.encode_batch(smiles).to(self.device)
                mask = (tokens != 0).float().to(self.device)
                preds = self.model(tokens, mask)
                predictions = preds.cpu().numpy().flatten()

        return np.array(predictions)

    def predict_with_uncertainty(self, smiles: Union[str, List[str]], n_samples: int = 10) -> tuple:
        """
        Predict with uncertainty estimation using dropout at test time.

        Args:
            smiles: SMILES string or list of SMILES strings
            n_samples: Number of forward passes for uncertainty estimation

        Returns:
            Tuple of (mean predictions, standard deviations)
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        # Enable dropout for uncertainty estimation
        self.model.train()

        all_predictions = []

        with torch.no_grad():
            for _ in range(n_samples):
                if self.model_type == 'gnn':
                    batch_preds = []
                    for s in smiles:
                        graph = self.featurizer.smiles_to_graph(s)
                        if graph is None:
                            batch_preds.append(np.nan)
                            continue

                        graph = graph.to(self.device)
                        graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=self.device)
                        pred = self.model(graph)
                        batch_preds.append(pred.cpu().item())
                    all_predictions.append(batch_preds)

                elif self.model_type == 'transformer':
                    tokens = self.tokenizer.encode_batch(smiles).to(self.device)
                    mask = (tokens != 0).float().to(self.device)
                    preds = self.model(tokens, mask)
                    all_predictions.append(preds.cpu().numpy().flatten())

        # Back to eval mode
        self.model.eval()

        all_predictions = np.array(all_predictions)
        mean_predictions = np.mean(all_predictions, axis=0)
        std_predictions = np.std(all_predictions, axis=0)

        return mean_predictions, std_predictions


def demo_predictions():
    """Demonstrate prediction functionality."""
    print("Molecular Property Prediction Demo")
    print("="*50)

    # Example molecules
    test_molecules = {
        'Ethanol': 'CCO',
        'Benzene': 'c1ccccc1',
        'Acetic acid': 'CC(=O)O',
        'Phenol': 'c1ccc(O)cc1',
        'Aspirin': 'CC(=O)Oc1ccccc1C(=O)O'
    }

    print("\nTest Molecules:")
    for name, smiles in test_molecules.items():
        print(f"  {name}: {smiles}")

    # Note: This is for demonstration. In practice, you'd load trained models.
    print("\n" + "="*50)
    print("NOTE: To use this predictor, first train models using train.py")
    print("="*50)

    # Example of how to use the predictor (would work with trained models)
    example_code = """
    # Example usage with trained model:
    predictor = MoleculePropertyPredictor(
        model_type='gnn',
        model_path='checkpoints/gnn_model.pt',
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

    # Single prediction
    smiles = 'CCO'
    prediction = predictor.predict(smiles)
    print(f"Predicted solubility for {smiles}: {prediction[0]:.3f}")

    # Batch prediction
    smiles_list = ['CCO', 'c1ccccc1', 'CC(=O)O']
    predictions = predictor.predict(smiles_list)
    for s, p in zip(smiles_list, predictions):
        print(f"{s}: {p:.3f}")

    # Prediction with uncertainty
    mean_pred, std_pred = predictor.predict_with_uncertainty(smiles, n_samples=20)
    print(f"Prediction: {mean_pred[0]:.3f} ± {std_pred[0]:.3f}")
    """

    print(example_code)


if __name__ == "__main__":
    demo_predictions()
