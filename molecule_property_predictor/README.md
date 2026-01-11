# Molecule Property Predictor

Predicts molecular properties (solubility, toxicity, logP, etc.) using Graph Neural Networks and Transformer models.

## Features

- **Graph Neural Networks (GNN)**: Operates on molecular graphs with atoms as nodes and bonds as edges
- **SMILES Transformer**: Sequence-based model for SMILES strings
- **Multiple architectures**: GCN, GAT, and Transformer-based models
- **Uncertainty estimation**: Monte Carlo dropout for prediction confidence
- **Flexible targets**: Can predict any molecular property

## Installation

```bash
pip install torch torch-geometric rdkit-pypi numpy pandas scikit-learn tqdm
```

## Usage

### 1. Train Models

```bash
cd molecule_property_predictor
python train.py
```

This will:
- Create a sample dataset
- Train both GNN and Transformer models
- Save checkpoints to `checkpoints/`

### 2. Make Predictions

```python
from predict import MoleculePropertyPredictor

# Load trained model
predictor = MoleculePropertyPredictor(
    model_type='gnn',
    model_path='checkpoints/gnn_model.pt'
)

# Predict single molecule
smiles = 'CCO'  # Ethanol
prediction = predictor.predict(smiles)
print(f"Predicted solubility: {prediction[0]:.3f}")

# Batch prediction
smiles_list = ['CCO', 'c1ccccc1', 'CC(=O)O']
predictions = predictor.predict(smiles_list)

# With uncertainty
mean, std = predictor.predict_with_uncertainty(smiles, n_samples=20)
print(f"Prediction: {mean[0]:.3f} ± {std[0]:.3f}")
```

### 3. Custom Dataset

```python
from data_utils import MoleculeFeaturizer, load_molecule_dataset
from models import MoleculeGNN
from train import train_gnn_model

# Load your data (CSV with 'smiles' and 'target' columns)
smiles_list, targets = load_molecule_dataset('your_data.csv')

# Create dataset and train
featurizer = MoleculeFeaturizer()
# ... (see train.py for complete example)
```

## Model Architecture

### GNN Model
- Input: Molecular graph (atoms and bonds)
- Layers: 3 GCN/GAT layers with batch normalization
- Pooling: Mean + Max global pooling
- Output: Property prediction

### Transformer Model
- Input: SMILES sequence
- Layers: 4 Transformer encoder layers
- Attention: Multi-head self-attention (8 heads)
- Output: Property prediction

## Applications

- Drug discovery (ADMET prediction)
- Materials science (property screening)
- Chemical safety (toxicity prediction)
- Process optimization (solubility, stability)

## Performance Tips

- Use GPU for faster training
- Increase model size for complex properties
- Use data augmentation (SMILES randomization)
- Combine GNN + descriptors for best results
