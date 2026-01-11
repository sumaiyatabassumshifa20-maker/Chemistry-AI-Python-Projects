"""
Data utilities for spectroscopy analysis.
Handles generation and processing of synthetic spectra.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
import torch
from torch.utils.data import Dataset


class SpectrumGenerator:
    """Generate synthetic spectroscopy data for training."""

    def __init__(self, spectrum_type: str = 'IR'):
        """
        Initialize generator.

        Args:
            spectrum_type: Type of spectrum ('IR', 'NMR', or 'UV-Vis')
        """
        self.spectrum_type = spectrum_type

        if spectrum_type == 'IR':
            self.wavenumber_range = (400, 4000)  # cm^-1
            self.n_points = 3600
        elif spectrum_type == 'NMR':
            self.ppm_range = (0, 12)  # ppm
            self.n_points = 1200
        elif spectrum_type == 'UV-Vis':
            self.wavelength_range = (200, 800)  # nm
            self.n_points = 600
        else:
            raise ValueError(f"Unknown spectrum type: {spectrum_type}")

    def generate_peak(self, x: np.ndarray, center: float, intensity: float,
                     width: float, shape: str = 'gaussian') -> np.ndarray:
        """
        Generate a spectral peak.

        Args:
            x: x-axis values
            center: Peak center
            intensity: Peak intensity
            width: Peak width
            shape: Peak shape ('gaussian' or 'lorentzian')

        Returns:
            Peak values
        """
        if shape == 'gaussian':
            return intensity * np.exp(-((x - center) ** 2) / (2 * width ** 2))
        elif shape == 'lorentzian':
            return intensity * (width ** 2) / ((x - center) ** 2 + width ** 2)
        else:
            raise ValueError(f"Unknown peak shape: {shape}")

    def generate_ir_spectrum(self, functional_groups: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic IR spectrum based on functional groups.

        Args:
            functional_groups: List of functional groups

        Returns:
            Tuple of (wavenumbers, intensities)
        """
        wavenumbers = np.linspace(self.wavenumber_range[0], self.wavenumber_range[1], self.n_points)
        spectrum = np.ones(self.n_points) * 0.95  # Baseline transmittance

        # Characteristic IR peaks for functional groups
        peak_database = {
            'O-H': [(3300, 0.3, 150)],  # Broad O-H stretch
            'N-H': [(3350, 0.4, 80)],   # N-H stretch
            'C-H': [(2950, 0.5, 50), (2850, 0.5, 50)],  # C-H stretch
            'C=O': [(1715, 0.2, 30)],   # C=O stretch (carbonyl)
            'C=C': [(1650, 0.6, 40)],   # C=C stretch
            'C-O': [(1100, 0.5, 60)],   # C-O stretch
            'C≡N': [(2250, 0.5, 40)],   # Nitrile
            'C≡C': [(2150, 0.6, 40)],   # Alkyne
            'aromatic': [(1600, 0.5, 30), (1500, 0.5, 30), (750, 0.5, 40)]  # Aromatic C=C
        }

        # Add peaks for each functional group
        for group in functional_groups:
            if group in peak_database:
                for center, intensity, width in peak_database[group]:
                    peak = self.generate_peak(wavenumbers, center, intensity, width, 'gaussian')
                    spectrum -= peak  # Absorption (decrease in transmittance)

        # Add noise
        noise = np.random.normal(0, 0.02, self.n_points)
        spectrum += noise
        spectrum = np.clip(spectrum, 0, 1)

        return wavenumbers, spectrum

    def generate_nmr_spectrum(self, proton_environments: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic 1H NMR spectrum.

        Args:
            proton_environments: List of dicts with 'ppm', 'intensity', 'multiplicity'

        Returns:
            Tuple of (ppm values, intensities)
        """
        ppm = np.linspace(self.ppm_range[0], self.ppm_range[1], self.n_points)
        spectrum = np.zeros(self.n_points)

        for env in proton_environments:
            center = env.get('ppm', 1.0)
            intensity = env.get('intensity', 1.0)
            multiplicity = env.get('multiplicity', 1)  # Number of peaks
            coupling = env.get('coupling', 7)  # Coupling constant in Hz

            # Convert Hz to ppm (approximate)
            coupling_ppm = coupling / 500  # Assuming 500 MHz spectrometer

            if multiplicity == 1:  # Singlet
                peak = self.generate_peak(ppm, center, intensity, 0.005, 'lorentzian')
                spectrum += peak
            else:  # Multiplet
                # Simple splitting pattern
                spacing = coupling_ppm
                for i in range(multiplicity):
                    offset = (i - (multiplicity - 1) / 2) * spacing
                    peak = self.generate_peak(ppm, center + offset, intensity / multiplicity,
                                             0.005, 'lorentzian')
                    spectrum += peak

        # Add noise
        noise = np.random.normal(0, 0.01, self.n_points)
        spectrum += noise
        spectrum = np.clip(spectrum, 0, None)

        return ppm, spectrum

    def generate_uv_vis_spectrum(self, chromophores: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic UV-Vis spectrum.

        Args:
            chromophores: List of dicts with 'lambda_max' and 'epsilon'

        Returns:
            Tuple of (wavelengths, absorbance)
        """
        wavelengths = np.linspace(self.wavelength_range[0], self.wavelength_range[1], self.n_points)
        spectrum = np.zeros(self.n_points)

        for chromophore in chromophores:
            lambda_max = chromophore.get('lambda_max', 300)
            epsilon = chromophore.get('epsilon', 1.0)
            width = chromophore.get('width', 30)

            peak = self.generate_peak(wavelengths, lambda_max, epsilon, width, 'gaussian')
            spectrum += peak

        # Add baseline
        spectrum += 0.05

        # Add noise
        noise = np.random.normal(0, 0.02, self.n_points)
        spectrum += noise
        spectrum = np.clip(spectrum, 0, None)

        return wavelengths, spectrum


class SpectrumDataset(Dataset):
    """PyTorch dataset for spectra."""

    def __init__(self, spectra: np.ndarray, labels: np.ndarray, label_type: str = 'classification'):
        """
        Initialize dataset.

        Args:
            spectra: Array of spectra [n_samples, n_points]
            labels: Labels (class indices or values)
            label_type: 'classification' or 'regression'
        """
        self.spectra = torch.tensor(spectra, dtype=torch.float32).unsqueeze(1)  # Add channel dim
        self.label_type = label_type

        if label_type == 'classification':
            self.labels = torch.tensor(labels, dtype=torch.long)
        else:
            self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.spectra[idx], self.labels[idx]


def create_sample_ir_dataset(n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Create sample IR dataset for functional group classification.

    Args:
        n_samples: Number of samples

    Returns:
        Tuple of (spectra, labels, class_names)
    """
    generator = SpectrumGenerator('IR')

    # Define compound classes
    compound_types = {
        0: ['C-H'],  # Alkane
        1: ['C-H', 'O-H'],  # Alcohol
        2: ['C-H', 'C=O'],  # Ketone
        3: ['C-H', 'C=O', 'O-H'],  # Carboxylic acid
        4: ['C-H', 'C=C', 'aromatic'],  # Aromatic
        5: ['C-H', 'N-H'],  # Amine
        6: ['C-H', 'C≡N'],  # Nitrile
    }

    class_names = ['Alkane', 'Alcohol', 'Ketone', 'Carboxylic Acid', 'Aromatic', 'Amine', 'Nitrile']

    spectra = []
    labels = []

    for i in range(n_samples):
        class_idx = np.random.randint(0, len(compound_types))
        functional_groups = compound_types[class_idx]

        _, spectrum = generator.generate_ir_spectrum(functional_groups)
        spectra.append(spectrum)
        labels.append(class_idx)

    return np.array(spectra), np.array(labels), class_names


def create_sample_nmr_dataset(n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sample NMR dataset for molecular weight prediction.

    Args:
        n_samples: Number of samples

    Returns:
        Tuple of (spectra, molecular_weights)
    """
    generator = SpectrumGenerator('NMR')

    spectra = []
    molecular_weights = []

    for i in range(n_samples):
        # Generate random proton environments
        n_environments = np.random.randint(2, 6)
        environments = []

        total_protons = 0
        for j in range(n_environments):
            ppm = np.random.uniform(0.5, 9.0)
            intensity = np.random.randint(1, 4)
            multiplicity = np.random.choice([1, 2, 3, 4], p=[0.3, 0.3, 0.2, 0.2])

            environments.append({
                'ppm': ppm,
                'intensity': intensity,
                'multiplicity': multiplicity
            })

            total_protons += intensity

        _, spectrum = generator.generate_nmr_spectrum(environments)
        spectra.append(spectrum)

        # Approximate molecular weight (simplified)
        mw = total_protons * 12 + np.random.normal(50, 20)
        molecular_weights.append(max(mw, 20))

    return np.array(spectra), np.array(molecular_weights)


def create_sample_uv_vis_dataset(n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sample UV-Vis dataset for conjugation length prediction.

    Args:
        n_samples: Number of samples

    Returns:
        Tuple of (spectra, conjugation_lengths)
    """
    generator = SpectrumGenerator('UV-Vis')

    spectra = []
    conjugation_lengths = []

    for i in range(n_samples):
        # Conjugation length affects lambda_max
        conj_length = np.random.randint(1, 10)

        # Simple model: longer conjugation -> red shift
        lambda_max = 250 + conj_length * 30 + np.random.normal(0, 10)
        epsilon = np.random.uniform(0.5, 2.0)

        chromophores = [{'lambda_max': lambda_max, 'epsilon': epsilon, 'width': 40}]

        _, spectrum = generator.generate_uv_vis_spectrum(chromophores)
        spectra.append(spectrum)
        conjugation_lengths.append(conj_length)

    return np.array(spectra), np.array(conjugation_lengths)


def preprocess_spectrum(spectrum: np.ndarray, normalize: bool = True,
                       baseline_correct: bool = True) -> np.ndarray:
    """
    Preprocess spectrum.

    Args:
        spectrum: Raw spectrum
        normalize: Whether to normalize
        baseline_correct: Whether to correct baseline

    Returns:
        Preprocessed spectrum
    """
    processed = spectrum.copy()

    # Baseline correction (simple linear)
    if baseline_correct:
        baseline = np.linspace(processed[0], processed[-1], len(processed))
        processed = processed - baseline

    # Normalization
    if normalize:
        min_val = processed.min()
        max_val = processed.max()
        if max_val - min_val > 1e-6:
            processed = (processed - min_val) / (max_val - min_val)

    return processed
