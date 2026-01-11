"""
Prediction script for reaction outcome.
"""

import torch
from data_utils import ReactionSMILESTokenizer, ReactionDataProcessor
from models import ReactionTransformer, ReactionPredictor


def demo_predictions():
    """Demonstrate reaction prediction."""
    print("Reaction Outcome Prediction Demo")
    print("="*60)

    # Example reactions
    examples = {
        'Esterification': 'CCO.CC(=O)O',
        'Amide formation': 'CCN.CC(=O)O',
        'Hydrolysis': 'CCOC(=O)C',
        'Oxidation': 'CCO',
        'Substitution': 'CCCl.O'
    }

    print("\nExample Reactions:")
    for name, reactants in examples.items():
        print(f"  {name}: {reactants}")

    print("\n" + "="*60)
    print("NOTE: First train the model using train.py")
    print("="*60)

    # Example usage code
    example_code = """
# Load trained model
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

# Predict with beam search (multiple candidates)
reactants = 'CCO.CC(=O)O'  # Ethanol + Acetic acid
predictions = predictor.predict(reactants, beam_size=5)

print(f"Reactants: {reactants}")
for i, (product, score) in enumerate(predictions):
    print(f"  Prediction {i+1}: {product} (score: {score:.2f})")

# Fast greedy prediction
product = predictor.predict_greedy(reactants)
print(f"Greedy prediction: {product}")

# Batch prediction
reactants_list = ['CCO.CC(=O)O', 'CCN.CC(=O)O', 'CCCl.O']
for reactants in reactants_list:
    product = predictor.predict_greedy(reactants)
    print(f"{reactants} >> {product}")
"""

    print(example_code)


if __name__ == "__main__":
    demo_predictions()
