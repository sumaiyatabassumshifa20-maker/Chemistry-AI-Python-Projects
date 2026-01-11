# Drug-Target Interaction Predictor

Predicts whether a drug molecule binds to a target protein using multimodal deep learning.

## Features

- **Multiple Architectures**: CNN, Transformer, and Siamese networks
- **Multimodal Learning**: Combines drug (SMILES) and protein (sequence) representations
- **Virtual Screening**: Find best drug candidates for a target or best targets for a drug
- **High Performance**: Efficient batch prediction for large-scale screening

## Installation

```bash
pip install torch rdkit-pypi numpy pandas scikit-learn biopython
```

## Usage

### 1. Train Models

```bash
cd drug_target_interaction
python train.py
```

This will train three models:
- CNN-based model (fast, good baseline)
- Transformer model (attention-based, interpretable)
- Siamese network (learns joint embedding space)

### 2. Make Predictions

```python
from predict import DrugTargetPredictor

# Load trained model
predictor = DrugTargetPredictor(
    model_type='cnn',
    model_path='checkpoints/cnn_model.pt'
)

# Predict interaction
drug = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
protein = 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK'

score = predictor.predict(drug, protein)
print(f"Interaction probability: {score[0]:.3f}")
```

### 3. Virtual Screening

```python
# Find best targets for a drug
drug = 'CC(=O)Oc1ccccc1C(=O)O'
protein_list = [prot1, prot2, prot3, ...]

top_targets = predictor.find_best_targets(drug, protein_list, top_k=10)
for protein, score in top_targets:
    print(f"Score: {score:.3f} - {protein[:50]}...")

# Find best drugs for a target
drugs_list = [smiles1, smiles2, smiles3, ...]
protein = 'TARGET_SEQUENCE'

top_drugs = predictor.find_best_drugs(drugs_list, protein, top_k=10)
for drug, score in top_drugs:
    print(f"Score: {score:.3f} - {drug}")
```

### 4. Batch Prediction

```python
# Predict many pairs efficiently
drugs = ['CCO', 'c1ccccc1', 'CC(=O)O', ...]
proteins = [seq1, seq2, seq3, ...]

scores = predictor.predict_batch(drugs, proteins, batch_size=64)
```

## Model Architectures

### CNN Model
- **Drug pathway**: Fully-connected layers on molecular fingerprint
- **Protein pathway**: 1D CNN on amino acid sequence
- **Combination**: Concatenation + prediction head
- **Speed**: Fast inference
- **Best for**: Large-scale screening

### Transformer Model
- **Drug encoding**: MLP projection to embedding space
- **Protein encoding**: Transformer encoder on sequence
- **Interaction**: Cross-attention between drug and protein
- **Interpretability**: Attention weights show important regions
- **Best for**: Understanding binding mechanisms

### Siamese Network
- **Drug encoder**: MLP to shared embedding space
- **Protein encoder**: Bidirectional LSTM to shared space
- **Interaction**: Similarity in embedding space
- **Embeddings**: Can visualize drug-protein landscape
- **Best for**: Exploring chemical/protein space

## Applications

- **Drug Discovery**: Virtual screening of compound libraries
- **Repurposing**: Find new uses for existing drugs
- **Target Identification**: Discover proteins a drug may interact with
- **Polypharmacology**: Understand off-target effects
- **Precision Medicine**: Personalized drug selection

## Performance Metrics

Models are evaluated using:
- **AUC-ROC**: Overall discrimination ability
- **F1 Score**: Balance of precision and recall
- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value
- **Recall**: Sensitivity

## Custom Datasets

To train on your own data, create a CSV with columns:
- `drug_smiles`: SMILES representation of drug
- `target_sequence`: Amino acid sequence of protein
- `interaction`: Binary label (1 = binds, 0 = no binding)

```python
from data_utils import DrugTargetDataset

# Load your data
dataset = DrugTargetDataset()
drugs, proteins, labels = dataset.load_from_csv('your_data.csv')

# Train as usual
```

## Tips for Better Performance

- Use larger protein context (increase `max_protein_length`)
- Augment data with SMILES randomization
- Use ensemble of multiple models
- Fine-tune on specific protein families
- Incorporate 3D structure information if available
