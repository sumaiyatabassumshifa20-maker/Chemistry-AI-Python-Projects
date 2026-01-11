# Reaction Outcome Predictor

Predicts products of chemical reactions from reactants using Transformer-based sequence-to-sequence models.

## Features

- **Transformer Architecture**: State-of-the-art seq2seq model for SMILES translation
- **Beam Search**: Multiple product candidates with confidence scores
- **Reaction SMILES**: Standard format for representing chemical reactions
- **Teacher Forcing**: Efficient training with parallel decoding
- **Greedy Decoding**: Fast prediction for large-scale screening

## Installation

```bash
pip install torch rdkit-pypi numpy pandas tqdm
```

## Usage

### 1. Train Model

```bash
cd reaction_outcome_predictor
python train.py
```

Training will:
- Create a sample reaction dataset
- Train Transformer model with attention
- Save best model to `checkpoints/`
- Report accuracy and loss

### 2. Predict Reactions

```python
from predict import ReactionPredictor
from models import ReactionTransformer
from data_utils import ReactionSMILESTokenizer
import torch

# Load model
tokenizer = ReactionSMILESTokenizer()
model = ReactionTransformer(
    vocab_size=len(tokenizer.vocab),
    d_model=256,
    nhead=8,
    num_encoder_layers=4,
    num_decoder_layers=4
)

checkpoint = torch.load('checkpoints/best_reaction_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])

# Create predictor
predictor = ReactionPredictor(model, tokenizer, device='cpu')

# Predict with beam search
reactants = 'CCO.CC(=O)O'  # Ethanol + Acetic acid
predictions = predictor.predict(reactants, beam_size=5)

for product, score in predictions:
    print(f"{product} (score: {score:.2f})")
```

### 3. Fast Greedy Prediction

```python
# Single prediction
product = predictor.predict_greedy('CCO.CC(=O)O')
print(f"Predicted product: {product}")

# Batch processing
reactants_list = [
    'CCO.CC(=O)O',
    'CCN.CC(=O)O',
    'CCCl.O'
]

for reactants in reactants_list:
    product = predictor.predict_greedy(reactants)
    print(f"{reactants} >> {product}")
```

## Model Architecture

### Encoder-Decoder Transformer
- **Input**: Reactants as SMILES sequence
- **Output**: Products as SMILES sequence
- **Encoder**: Transforms reactants to latent representation
- **Decoder**: Generates products autoregressively
- **Attention**: Multi-head self-attention and cross-attention
- **Positional Encoding**: Sine/cosine position embeddings

### Key Components
```
Reactants SMILES
    ↓
Tokenizer (character-level)
    ↓
Embedding + Positional Encoding
    ↓
Transformer Encoder (4-6 layers)
    ↓
Encoded Representation
    ↓
Transformer Decoder (4-6 layers)
    ↓
Output Projection
    ↓
Products SMILES
```

## Reaction SMILES Format

Reactions are represented as: `reactants>>products`

Examples:
- Esterification: `CCO.CC(=O)O>>CCOC(=O)C`
- Amide formation: `CCN.CC(=O)O>>CCNC(=O)C`
- Hydrolysis: `CCOC(=O)C>>CCO.CC(=O)O`

Multiple reactants separated by `.`

## Beam Search vs Greedy Decoding

### Beam Search
- Explores multiple hypotheses simultaneously
- Returns top-k product candidates
- Better for finding diverse solutions
- Slower but more accurate

### Greedy Decoding
- Selects most likely token at each step
- Returns single prediction
- 5-10x faster
- Good for high-confidence reactions

## Applications

- **Retrosynthesis Planning**: Predict synthetic routes
- **Reaction Condition Optimization**: Explore possible products
- **Chemical Education**: Learn reaction mechanisms
- **Drug Discovery**: Design synthetic pathways
- **Process Chemistry**: Predict side products

## Training Tips

1. **Data Quality**: Use validated reaction databases (USPTO, Reaxys)
2. **Data Augmentation**: SMILES randomization to increase robustness
3. **Curriculum Learning**: Start with simple reactions, increase complexity
4. **Hyperparameters**:
   - Learning rate: 1e-4 with warmup
   - Batch size: 32-64
   - Model dim: 256-512
   - Layers: 4-6 encoder/decoder

## Custom Dataset

Create CSV with column `reaction_smiles`:
```csv
reaction_smiles
CCO.CC(=O)O>>CCOC(=O)C
CCN.CC(=O)O>>CCNC(=O)C
...
```

Then train:
```python
from data_utils import load_reaction_dataset, ReactionDataset

reactions = load_reaction_dataset('your_reactions.csv')
dataset = ReactionDataset(reactions, tokenizer)
# Continue with training...
```

## Performance Metrics

- **Exact Match Accuracy**: Fraction of perfectly predicted products
- **Token Accuracy**: Fraction of correctly predicted tokens
- **BLEU Score**: Sequence similarity metric
- **SMILES Validity**: Fraction of chemically valid predictions

## Advanced Features

### Condition-Aware Prediction
Extend model to include reaction conditions (temperature, solvent, catalyst):
```
reactants + conditions >> products
```

### Multi-Step Synthesis
Chain predictions for retrosynthetic planning:
```
target >> intermediate1 >> intermediate2 >> starting_materials
```

### Reaction Classification
Add auxiliary task to predict reaction type (substitution, addition, etc.)
