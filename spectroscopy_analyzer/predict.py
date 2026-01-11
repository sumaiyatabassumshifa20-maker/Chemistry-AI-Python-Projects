"""
Prediction and visualization for spectroscopy analysis.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple
from models import get_model
from data_utils import SpectrumGenerator, preprocess_spectrum


class SpectrumAnalyzer:
    """Analyzer for different types of spectra."""

    def __init__(self, model_type: str, model_path: str, device: str = 'cpu', **model_kwargs):
        """
        Initialize analyzer.

        Args:
            model_type: Type of model ('cnn', 'resnet', 'regressor', etc.)
            model_path: Path to saved model weights
            device: Device to run on
            **model_kwargs: Model-specific arguments
        """
        self.device = torch.device(device)
        self.model_type = model_type

        # Load model
        self.model = get_model(model_type, **model_kwargs)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()

    def predict(self, spectrum: np.ndarray, preprocess: bool = True) -> np.ndarray:
        """
        Predict from spectrum.

        Args:
            spectrum: Input spectrum
            preprocess: Whether to preprocess

        Returns:
            Predictions (class probabilities or values)
        """
        if preprocess:
            spectrum = preprocess_spectrum(spectrum)

        # Convert to tensor
        spectrum_tensor = torch.tensor(spectrum, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        spectrum_tensor = spectrum_tensor.to(self.device)

        with torch.no_grad():
            output = self.model(spectrum_tensor)

            if self.model_type in ['cnn', 'resnet']:
                # Classification
                probs = torch.softmax(output, dim=1)
                return probs.cpu().numpy()[0]
            else:
                # Regression
                return output.cpu().numpy()[0]

    def predict_with_attention(self, spectrum: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with attention weights (if model supports it).

        Args:
            spectrum: Input spectrum

        Returns:
            Tuple of (predictions, attention_weights)
        """
        if self.model_type != 'attention':
            raise ValueError("Model must be AttentionSpectrumCNN")

        spectrum = preprocess_spectrum(spectrum)
        spectrum_tensor = torch.tensor(spectrum, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        spectrum_tensor = spectrum_tensor.to(self.device)

        with torch.no_grad():
            output, attention = self.model(spectrum_tensor, return_attention=True)
            probs = torch.softmax(output, dim=1)

        return probs.cpu().numpy()[0], attention.cpu().numpy()[0, 0]


def plot_spectrum(x_values: np.ndarray, spectrum: np.ndarray,
                 title: str = "Spectrum", xlabel: str = "X", ylabel: str = "Intensity",
                 peaks: Optional[list] = None):
    """
    Plot spectrum.

    Args:
        x_values: X-axis values
        spectrum: Spectrum intensities
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        peaks: Optional list of peak positions to mark
    """
    plt.figure(figsize=(12, 6))
    plt.plot(x_values, spectrum, linewidth=1.5, color='blue')

    if peaks is not None:
        for peak in peaks:
            plt.axvline(x=peak, color='red', linestyle='--', alpha=0.5)

    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}.png', dpi=150)
    plt.close()
    print(f"Plot saved: {title.replace(' ', '_')}.png")


def plot_prediction_with_spectrum(x_values: np.ndarray, spectrum: np.ndarray,
                                  predictions: np.ndarray, class_names: list,
                                  title: str = "Spectrum Classification"):
    """
    Plot spectrum with prediction probabilities.

    Args:
        x_values: X-axis values
        spectrum: Spectrum intensities
        predictions: Class probabilities
        class_names: Names of classes
        title: Plot title
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Plot spectrum
    ax1.plot(x_values, spectrum, linewidth=1.5, color='blue')
    ax1.set_xlabel('Wavenumber (cm⁻¹)', fontsize=12)
    ax1.set_ylabel('Transmittance', fontsize=12)
    ax1.set_title('IR Spectrum', fontsize=14)
    ax1.grid(True, alpha=0.3)

    # Plot predictions
    colors = plt.cm.viridis(np.linspace(0, 1, len(class_names)))
    bars = ax2.barh(class_names, predictions, color=colors)
    ax2.set_xlabel('Probability', fontsize=12)
    ax2.set_title('Predicted Functional Groups', fontsize=14)
    ax2.set_xlim(0, 1)

    # Add value labels
    for i, (bar, prob) in enumerate(zip(bars, predictions)):
        ax2.text(prob + 0.02, i, f'{prob:.3f}', va='center')

    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}.png', dpi=150)
    plt.close()
    print(f"Plot saved: {title.replace(' ', '_')}.png")


def plot_attention_weights(x_values: np.ndarray, spectrum: np.ndarray,
                          attention: np.ndarray, title: str = "Attention Analysis"):
    """
    Plot spectrum with attention weights.

    Args:
        x_values: X-axis values
        spectrum: Spectrum intensities
        attention: Attention weights
        title: Plot title
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Plot spectrum
    ax1.plot(x_values, spectrum, linewidth=1.5, color='blue')
    ax1.set_ylabel('Intensity', fontsize=12)
    ax1.set_title('Spectrum', fontsize=14)
    ax1.grid(True, alpha=0.3)

    # Interpolate attention to match spectrum length
    if len(attention) != len(spectrum):
        attention_interp = np.interp(
            np.linspace(0, len(attention), len(spectrum)),
            np.arange(len(attention)),
            attention
        )
    else:
        attention_interp = attention

    # Plot attention
    ax2.fill_between(x_values, attention_interp, alpha=0.6, color='red')
    ax2.set_xlabel('X-axis', fontsize=12)
    ax2.set_ylabel('Attention Weight', fontsize=12)
    ax2.set_title('Attention Weights (Important Regions)', fontsize=14)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}.png', dpi=150)
    plt.close()
    print(f"Plot saved: {title.replace(' ', '_')}.png")


def demo_analysis():
    """Demonstrate spectroscopy analysis."""
    print("Spectroscopy Analysis Demo")
    print("="*60)

    # Generate sample spectra
    generator = SpectrumGenerator('IR')

    # Generate IR spectrum for an alcohol
    print("\nGenerating IR spectrum for alcohol...")
    functional_groups = ['C-H', 'O-H', 'C-O']
    wavenumbers, spectrum = generator.generate_ir_spectrum(functional_groups)

    # Plot spectrum
    plot_spectrum(wavenumbers, spectrum, "Sample_IR_Spectrum", "Wavenumber (cm⁻¹)", "Transmittance")

    print("\n" + "="*60)
    print("NOTE: To use the analyzer, first train models using train.py")
    print("="*60)

    # Example usage code
    example_code = """
# Load trained IR classifier
class_names = ['Alkane', 'Alcohol', 'Ketone', 'Carboxylic Acid',
               'Aromatic', 'Amine', 'Nitrile']

analyzer = SpectrumAnalyzer(
    model_type='cnn',
    model_path='checkpoints/ir_classifier.pt',
    input_length=3600,
    num_classes=7
)

# Predict functional groups
predictions = analyzer.predict(spectrum)

print("Predicted functional groups:")
for name, prob in zip(class_names, predictions):
    if prob > 0.1:
        print(f"  {name}: {prob:.3f}")

# Visualize
plot_prediction_with_spectrum(
    wavenumbers, spectrum, predictions, class_names
)

# For NMR regression
nmr_analyzer = SpectrumAnalyzer(
    model_type='regressor',
    model_path='checkpoints/nmr_regressor.pt',
    input_length=1200,
    output_dim=1
)

predicted_mw = nmr_analyzer.predict(nmr_spectrum)
print(f"Predicted molecular weight: {predicted_mw[0]:.1f} g/mol")
"""

    print(example_code)

    # Generate NMR example
    print("\nGenerating sample NMR spectrum...")
    nmr_gen = SpectrumGenerator('NMR')
    environments = [
        {'ppm': 7.2, 'intensity': 5, 'multiplicity': 1},  # Aromatic
        {'ppm': 3.8, 'intensity': 3, 'multiplicity': 1},  # OCH3
        {'ppm': 1.2, 'intensity': 2, 'multiplicity': 3}   # CH2
    ]
    ppm, nmr_spectrum = nmr_gen.generate_nmr_spectrum(environments)
    plot_spectrum(ppm, nmr_spectrum, "Sample_NMR_Spectrum", "Chemical Shift (ppm)", "Intensity")

    # Generate UV-Vis example
    print("\nGenerating sample UV-Vis spectrum...")
    uv_gen = SpectrumGenerator('UV-Vis')
    chromophores = [{'lambda_max': 350, 'epsilon': 1.5, 'width': 40}]
    wavelengths, uv_spectrum = uv_gen.generate_uv_vis_spectrum(chromophores)
    plot_spectrum(wavelengths, uv_spectrum, "Sample_UV_Vis_Spectrum", "Wavelength (nm)", "Absorbance")


if __name__ == "__main__":
    demo_analysis()
