# Getting Started Guide

Welcome to the Chemistry + AI + Python Projects collection! This guide will help you set up and run your first examples.

## Prerequisites

- Python 3.8 or higher
- Basic understanding of Python programming
- Familiarity with command line/terminal
- (Optional) CUDA-capable GPU for faster training

## Step-by-Step Setup

### 1. Verify Python Installation

```bash
python --version
# Should show Python 3.8 or higher
```

### 2. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv chem_ai_env

# Activate it
# On Windows:
chem_ai_env\Scripts\activate
# On macOS/Linux:
source chem_ai_env/bin/activate
```

### 3. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# This will install:
# - PyTorch (deep learning)
# - RDKit (chemistry)
# - NumPy, SciPy (numerical computing)
# - Matplotlib (visualization)
# - And more...
```

**Note**: Installation may take 5-15 minutes depending on your internet speed.

### 4. Test Installation

```bash
# Run comprehensive demo
python run_all_demos.py
```

If everything is set up correctly, you should see output from all 5 projects.

## Running Your First Project

Let's start with **Project 5: Spectroscopy Analyzer** (easiest to visualize):

### Step 1: Generate Sample Spectra

```bash
cd spectroscopy_analyzer
python predict.py
```

This generates sample IR, NMR, and UV-Vis spectra and saves plots as PNG files.

### Step 2: Train a Model

```bash
python train.py
```

This will:
- Create synthetic training data
- Train IR classifier and NMR regressor
- Save models to `checkpoints/`
- Take 10-20 minutes on CPU

### Step 3: View Results

Check the `checkpoints/` directory for saved models and the current directory for generated plots.

## Next Steps

### Explore Other Projects

Try each project in order of complexity:

1. **Spectroscopy Analyzer** ✓ (You just did this!)
2. **Molecule Property Predictor** - GNNs for molecular properties
3. **Virtual Chemical Lab** - Reaction kinetics simulation
4. **Drug-Target Interaction** - Multimodal learning
5. **Reaction Outcome Predictor** - Advanced Transformers

### Modify and Experiment

Each project is fully documented. Try:

- Changing model architectures
- Adjusting hyperparameters
- Creating custom datasets
- Adding new features

### Use Real Data

All projects support custom datasets:

```python
# Example: Custom molecular dataset
from data_utils import load_molecule_dataset

smiles_list, targets = load_molecule_dataset('your_data.csv')
# Continue with training...
```

## Common Issues and Solutions

### Issue: "Module not found" error

**Solution**: Make sure you've activated your virtual environment and installed requirements.

```bash
# Reactivate environment
source chem_ai_env/bin/activate  # or chem_ai_env\Scripts\activate on Windows

# Reinstall requirements
pip install -r requirements.txt
```

### Issue: RDKit installation fails

**Solution**: RDKit can be tricky. Try conda:

```bash
conda install -c conda-forge rdkit
```

Or use pre-built wheels:

```bash
pip install rdkit-pypi
```

### Issue: CUDA out of memory

**Solution**: Reduce batch size in training scripts or use CPU:

```python
device = torch.device('cpu')  # Force CPU usage
```

### Issue: Training is very slow

**Solution**:
- Use smaller datasets for testing
- Reduce model size (fewer layers/units)
- Use GPU if available
- Or just be patient - initial training takes time!

## Understanding the Output

### Training Output

```
Epoch 10/50
  Train Loss: 0.4521, Train Acc: 0.8234
  Val Loss: 0.5123, Val Acc: 0.7891
```

- **Loss**: Lower is better (how wrong predictions are)
- **Accuracy**: Higher is better (fraction correct)
- **Val**: Validation set performance (unseen data)

### Model Files

```
checkpoints/
├── ir_classifier.pt       # Trained IR model
├── nmr_regressor.pt       # Trained NMR model
└── best_model.pt          # Best performing model
```

Load these for inference without retraining.

## Tips for Success

1. **Start Small**: Begin with small datasets and fewer epochs
2. **Read READMEs**: Each project has detailed documentation
3. **Check Examples**: Look at `predict.py` for usage examples
4. **Visualize**: Always plot your results to understand them
5. **Experiment**: Don't be afraid to modify the code!

## Getting Help

- Check project-specific READMEs
- Review code comments (extensively documented)
- Look at example outputs
- Understand error messages (they're usually informative)

## What's Next?

Once comfortable with the basics:

1. **Combine Projects**: Use outputs from one as inputs to another
2. **Real Datasets**: Find chemistry datasets online (ChEMBL, PubChem, USPTO)
3. **Advanced Features**: Explore attention mechanisms, ensemble models, etc.
4. **Share Results**: Document your experiments and share with the community

## Quick Reference

### Project Commands

```bash
# Run all demos
python run_all_demos.py

# Train specific project
cd <project_name>
python train.py

# Make predictions
python predict.py

# View results
ls checkpoints/        # Saved models
ls *.png              # Generated plots
```

### File Organization

- `data_utils.py` - Data loading and preprocessing
- `models.py` - Neural network architectures
- `train.py` - Training loop and evaluation
- `predict.py` - Inference and visualization
- `README.md` - Project-specific documentation

## Resources

### Learning Materials

- **PyTorch Tutorial**: https://pytorch.org/tutorials/
- **RDKit Documentation**: https://www.rdkit.org/docs/
- **Chemistry Databases**: ChEMBL, PubChem, DrugBank

### Recommended Reading

- Deep Learning for Molecules and Materials (review papers)
- Graph Neural Networks for Chemistry
- Transformers for Chemical Reactions

## Success Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created
- [ ] Dependencies installed
- [ ] `run_all_demos.py` runs successfully
- [ ] First model trained
- [ ] Results visualized
- [ ] Ready to explore more!

---

**Congratulations!** You're now ready to explore AI-driven chemistry. Have fun experimenting!

For questions or issues, check the individual project READMEs or review the code comments.
