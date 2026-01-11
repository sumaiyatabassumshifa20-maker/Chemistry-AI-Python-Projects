@echo off
REM Quick script to push to GitHub (Windows)

echo ================================================
echo  Pushing Chemistry + AI Projects to GitHub
echo ================================================
echo.

REM Initialize git if needed
if not exist ".git" (
    echo Initializing Git repository...
    git init
    echo.
)

REM Add remote
echo Setting up GitHub remote...
git remote remove origin 2>nul
git remote add origin https://github.com/sumaiyatabassumshifa20-maker/Chemistry-AI-Python-Projects.git
echo.

REM Show status
echo Current status:
git status
echo.

REM Add all files
echo Adding all files...
git add .
echo.

REM Commit
echo Creating commit...
git commit -m "Complete implementation of 5 Chemistry + AI projects - Molecule Property Predictor (GNN + Transformers) - Drug-Target Interaction Predictor (Multimodal) - Reaction Outcome Predictor (Seq2Seq Transformer) - Virtual Chemical Lab Simulator (Kinetics + RL) - AI-Driven Spectroscopy Analyzer (CNN)"
echo.

REM Set branch to main
echo Setting branch to main...
git branch -M main
echo.

REM Push
echo Pushing to GitHub...
echo NOTE: You may need to authenticate with your Personal Access Token
echo.
git push -u origin main

echo.
echo ================================================
echo  Done! Check: https://github.com/sumaiyatabassumshifa20-maker/Chemistry-AI-Python-Projects
echo ================================================
pause
