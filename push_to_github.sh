#!/bin/bash
# Quick script to push to GitHub (macOS/Linux)

echo "================================================"
echo " Pushing Chemistry + AI Projects to GitHub"
echo "================================================"
echo ""

# Initialize git if needed
if [ ! -d ".git" ]; then
    echo "Initializing Git repository..."
    git init
    echo ""
fi

# Add remote
echo "Setting up GitHub remote..."
git remote remove origin 2>/dev/null
git remote add origin https://github.com/sumaiyatabassumshifa20-maker/Chemistry-AI-Python-Projects.git
echo ""

# Show status
echo "Current status:"
git status
echo ""

# Add all files
echo "Adding all files..."
git add .
echo ""

# Commit
echo "Creating commit..."
git commit -m "Complete implementation of 5 Chemistry + AI projects

- Molecule Property Predictor (GNN + Transformers)
- Drug-Target Interaction Predictor (Multimodal)
- Reaction Outcome Predictor (Seq2Seq Transformer)
- Virtual Chemical Lab Simulator (Kinetics + RL)
- AI-Driven Spectroscopy Analyzer (CNN)

All projects include complete working code, training scripts, prediction tools, and comprehensive documentation."
echo ""

# Set branch to main
echo "Setting branch to main..."
git branch -M main
echo ""

# Push
echo "Pushing to GitHub..."
echo "NOTE: You may need to authenticate with your Personal Access Token"
echo ""
git push -u origin main

echo ""
echo "================================================"
echo " Done! Check: https://github.com/sumaiyatabassumshifa20-maker/Chemistry-AI-Python-Projects"
echo "================================================"
