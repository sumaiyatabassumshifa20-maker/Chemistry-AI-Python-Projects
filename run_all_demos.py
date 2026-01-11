"""
Comprehensive demo script running all 5 chemistry + AI projects.
"""

import sys
import os

def print_header(title):
    """Print formatted section header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def run_molecule_property_predictor():
    """Demo: Molecule Property Predictor"""
    print_header("PROJECT 1: MOLECULE PROPERTY PREDICTOR")

    try:
        sys.path.insert(0, 'molecule_property_predictor')
        from data_utils import MoleculeFeaturizer, create_sample_dataset
        from models import SMILESTokenizer

        print("Creating sample molecular dataset...")
        df = create_sample_dataset(n_samples=10)
        print(f"Generated {len(df)} molecules")
        print("\nSample molecules:")
        print(df.head())

        print("\nFeaturizing molecules...")
        featurizer = MoleculeFeaturizer()
        smiles = 'CCO'  # Ethanol
        graph = featurizer.smiles_to_graph(smiles)
        descriptors = featurizer.calculate_descriptors(smiles)

        print(f"\nEthanol (CCO):")
        print(f"  Number of atoms: {graph.x.shape[0]}")
        print(f"  Number of bonds: {graph.edge_index.shape[1] // 2}")
        print(f"  Molecular descriptors: {descriptors}")

        print("\n✓ Molecule Property Predictor demo completed successfully")

    except Exception as e:
        print(f"✗ Error in Molecule Property Predictor: {e}")
    finally:
        sys.path.remove('molecule_property_predictor')


def run_drug_target_interaction():
    """Demo: Drug-Target Interaction Predictor"""
    print_header("PROJECT 2: DRUG-TARGET INTERACTION PREDICTOR")

    try:
        sys.path.insert(0, 'drug_target_interaction')
        from data_utils import DrugTargetDataset, create_drug_fingerprint, ProteinFeaturizer

        print("Creating sample drug-target dataset...")
        dataset = DrugTargetDataset()
        df = dataset.create_sample_dataset(n_samples=10)

        print(f"Generated {len(df)} drug-target pairs")
        print(f"Positive interactions: {df['interaction'].sum()}")

        print("\nSample pairs:")
        print(df.head())

        print("\nFeaturizing drug and protein...")
        drug_fp = create_drug_fingerprint('CCO')
        print(f"  Drug fingerprint shape: {drug_fp.shape}")

        protein_featurizer = ProteinFeaturizer()
        protein_seq = 'MKTAYIAKQRQISFVKSHFSRQ'
        protein_feat = protein_featurizer.sequence_to_indices(protein_seq, max_length=100)
        print(f"  Protein encoding shape: {protein_feat.shape}")

        print("\n✓ Drug-Target Interaction demo completed successfully")

    except Exception as e:
        print(f"✗ Error in Drug-Target Interaction: {e}")
    finally:
        sys.path.remove('drug_target_interaction')


def run_reaction_outcome_predictor():
    """Demo: Reaction Outcome Predictor"""
    print_header("PROJECT 3: REACTION OUTCOME PREDICTOR")

    try:
        sys.path.insert(0, 'reaction_outcome_predictor')
        from data_utils import ReactionSMILESTokenizer, create_sample_reaction_dataset

        print("Creating sample reaction dataset...")
        df = create_sample_reaction_dataset(n_samples=10)
        print(f"Generated {len(df)} reactions")

        print("\nSample reactions:")
        for i in range(min(5, len(df))):
            print(f"  {df['reaction_smiles'].iloc[i]}")

        print("\nTokenizing reactions...")
        tokenizer = ReactionSMILESTokenizer()
        reaction = 'CCO.CC(=O)O>>CCOC(=O)C'
        tokens = tokenizer.tokenize(reaction)
        print(f"  Reaction: {reaction}")
        print(f"  Tokens: {tokens[:20]}...")  # Show first 20 tokens
        print(f"  Vocabulary size: {len(tokenizer.vocab)}")

        print("\n✓ Reaction Outcome Predictor demo completed successfully")

    except Exception as e:
        print(f"✗ Error in Reaction Outcome Predictor: {e}")
    finally:
        sys.path.remove('reaction_outcome_predictor')


def run_virtual_chemical_lab():
    """Demo: Virtual Chemical Lab Simulator"""
    print_header("PROJECT 4: VIRTUAL CHEMICAL LAB SIMULATOR")

    try:
        sys.path.insert(0, 'virtual_chemical_lab')
        from simulator import FirstOrderReaction, ReversibleReaction
        import numpy as np

        print("Simulating first-order reaction: A -> B")
        reaction1 = FirstOrderReaction(k=0.5, A_init=1.0)
        time = np.linspace(0, 10, 100)
        result1 = reaction1.simulate(time, temperature=298)

        print(f"  Initial [A]: {result1[0, 0]:.3f} M")
        print(f"  Final [A]: {result1[-1, 0]:.3f} M")
        print(f"  Final [B]: {result1[-1, 1]:.3f} M")

        print("\nSimulating reversible reaction: A + B <-> C + D")
        reaction2 = ReversibleReaction(kf=0.5, kr=0.1, A_init=1.0, B_init=1.0)
        result2 = reaction2.simulate(time, temperature=298)

        K_eq = reaction2.equilibrium_constant(298)
        print(f"  Equilibrium constant: {K_eq:.3f}")
        print(f"  Final [C]: {result2[-1, 2]:.3f} M")
        print(f"  Final [D]: {result2[-1, 3]:.3f} M")

        print("\n✓ Virtual Chemical Lab demo completed successfully")

    except Exception as e:
        print(f"✗ Error in Virtual Chemical Lab: {e}")
    finally:
        sys.path.remove('virtual_chemical_lab')


def run_spectroscopy_analyzer():
    """Demo: AI-Driven Spectroscopy Analyzer"""
    print_header("PROJECT 5: AI-DRIVEN SPECTROSCOPY ANALYZER")

    try:
        sys.path.insert(0, 'spectroscopy_analyzer')
        from data_utils import SpectrumGenerator
        import numpy as np

        print("Generating synthetic spectra...")

        # IR spectrum
        ir_gen = SpectrumGenerator('IR')
        functional_groups = ['C-H', 'O-H', 'C=O']
        wavenumbers, ir_spectrum = ir_gen.generate_ir_spectrum(functional_groups)
        print(f"  IR spectrum generated: {len(ir_spectrum)} points")
        print(f"  Wavenumber range: {wavenumbers[0]:.0f} - {wavenumbers[-1]:.0f} cm⁻¹")
        print(f"  Functional groups: {', '.join(functional_groups)}")

        # NMR spectrum
        nmr_gen = SpectrumGenerator('NMR')
        environments = [
            {'ppm': 7.2, 'intensity': 5, 'multiplicity': 1},
            {'ppm': 3.8, 'intensity': 3, 'multiplicity': 1},
        ]
        ppm, nmr_spectrum = nmr_gen.generate_nmr_spectrum(environments)
        print(f"\n  NMR spectrum generated: {len(nmr_spectrum)} points")
        print(f"  Chemical shift range: {ppm[0]:.1f} - {ppm[-1]:.1f} ppm")
        print(f"  Number of environments: {len(environments)}")

        # UV-Vis spectrum
        uv_gen = SpectrumGenerator('UV-Vis')
        chromophores = [{'lambda_max': 350, 'epsilon': 1.5}]
        wavelengths, uv_spectrum = uv_gen.generate_uv_vis_spectrum(chromophores)
        print(f"\n  UV-Vis spectrum generated: {len(uv_spectrum)} points")
        print(f"  Wavelength range: {wavelengths[0]:.0f} - {wavelengths[-1]:.0f} nm")
        print(f"  λ_max: {chromophores[0]['lambda_max']} nm")

        print("\n✓ Spectroscopy Analyzer demo completed successfully")

    except Exception as e:
        print(f"✗ Error in Spectroscopy Analyzer: {e}")
    finally:
        sys.path.remove('spectroscopy_analyzer')


def main():
    """Run all project demos."""
    print("\n" + "="*70)
    print("  CHEMISTRY + AI + PYTHON PROJECTS")
    print("  Comprehensive Demo of All 5 Projects")
    print("="*70)

    # Run all demos
    run_molecule_property_predictor()
    run_drug_target_interaction()
    run_reaction_outcome_predictor()
    run_virtual_chemical_lab()
    run_spectroscopy_analyzer()

    # Summary
    print("\n" + "="*70)
    print("  ALL DEMOS COMPLETED")
    print("="*70)

    print("\nProject Summary:")
    print("  1. ✓ Molecule Property Predictor (GNN + SMILES)")
    print("  2. ✓ Drug-Target Interaction Predictor (Multimodal)")
    print("  3. ✓ Reaction Outcome Predictor (Transformer)")
    print("  4. ✓ Virtual Chemical Lab Simulator (Kinetics + RL)")
    print("  5. ✓ AI-Driven Spectroscopy Analyzer (CNN)")

    print("\nNext Steps:")
    print("  - Train models: cd into each project and run train.py")
    print("  - Make predictions: Use predict.py in each project")
    print("  - Customize: Modify models and datasets for your needs")

    print("\nFor detailed usage, see README.md in each project directory")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
