"""
CNN models for spectroscopy analysis.
Includes classification and regression architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectrumCNN(nn.Module):
    """
    1D CNN for spectrum classification.
    Detects characteristic peaks and patterns.
    """

    def __init__(self, input_length: int = 3600, num_classes: int = 7, dropout: float = 0.3):
        """
        Initialize model.

        Args:
            input_length: Length of input spectrum
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super(SpectrumCNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv1d(1, 32, kernel_size=15, stride=2, padding=7)
        self.bn1 = nn.BatchNorm1d(32)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=11, stride=2, padding=5)
        self.bn2 = nn.BatchNorm1d(64)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3)
        self.bn3 = nn.BatchNorm1d(128)

        self.conv4 = nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2)
        self.bn4 = nn.BatchNorm1d(256)

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Fully connected layers
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input spectrum [batch, 1, length]

        Returns:
            Class logits [batch, num_classes]
        """
        # Conv blocks
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))

        # Global pooling
        x = self.global_pool(x).squeeze(-1)

        # Classification head
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class SpectrumResNet(nn.Module):
    """
    ResNet-style architecture for spectrum analysis.
    Uses residual connections for deeper networks.
    """

    def __init__(self, input_length: int = 3600, num_classes: int = 7, dropout: float = 0.3):
        super(SpectrumResNet, self).__init__()

        self.conv1 = nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7)
        self.bn1 = nn.BatchNorm1d(64)

        # Residual blocks
        self.res_block1 = ResidualBlock(64, 64)
        self.res_block2 = ResidualBlock(64, 128, stride=2)
        self.res_block3 = ResidualBlock(128, 256, stride=2)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))

        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.res_block3(x)

        x = self.global_pool(x).squeeze(-1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class ResidualBlock(nn.Module):
    """Residual block for 1D convolutions."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, stride=stride, padding=3)
        self.bn1 = nn.BatchNorm1d(out_channels)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7, padding=3)
        self.bn2 = nn.BatchNorm1d(out_channels)

        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = x

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += self.shortcut(residual)
        out = F.relu(out)

        return out


class SpectrumRegressor(nn.Module):
    """
    CNN for spectrum regression (predicting continuous values).
    Similar architecture but with regression head.
    """

    def __init__(self, input_length: int = 1200, output_dim: int = 1, dropout: float = 0.3):
        super(SpectrumRegressor, self).__init__()

        self.conv1 = nn.Conv1d(1, 64, kernel_size=11, stride=2, padding=5)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3)
        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2)
        self.bn3 = nn.BatchNorm1d(256)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_dim)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_pool(x).squeeze(-1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x


class AttentionSpectrumCNN(nn.Module):
    """
    CNN with attention mechanism for interpretable peak detection.
    Attention weights show which spectral regions are important.
    """

    def __init__(self, input_length: int = 3600, num_classes: int = 7, dropout: float = 0.3):
        super(AttentionSpectrumCNN, self).__init__()

        # Feature extraction
        self.conv1 = nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=11, stride=2, padding=5)
        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = nn.Conv1d(128, 256, kernel_size=7, stride=2, padding=3)
        self.bn3 = nn.BatchNorm1d(256)

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(128, 1, kernel_size=1),
            nn.Sigmoid()
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Classification head
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x, return_attention=False):
        """
        Forward pass.

        Args:
            x: Input spectrum
            return_attention: Whether to return attention weights

        Returns:
            Logits (and optionally attention weights)
        """
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # Compute attention
        attention_weights = self.attention(x)

        # Apply attention
        x = x * attention_weights

        # Pool and classify
        x = self.global_pool(x).squeeze(-1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)

        if return_attention:
            return logits, attention_weights
        return logits


class MultiTaskSpectrumModel(nn.Module):
    """
    Multi-task model that predicts multiple properties simultaneously.
    Shares feature extraction, separate heads for each task.
    """

    def __init__(self, input_length: int = 3600, num_classes: int = 7,
                 num_regression_targets: int = 1, dropout: float = 0.3):
        super(MultiTaskSpectrumModel, self).__init__()

        # Shared feature extractor
        self.conv1 = nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=11, stride=2, padding=5)
        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = nn.Conv1d(128, 256, kernel_size=7, stride=2, padding=3)
        self.bn3 = nn.BatchNorm1d(256)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Shared representation
        self.shared_fc = nn.Linear(256, 128)

        # Classification head
        self.class_fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

        # Regression head
        self.regress_fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_regression_targets)
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input spectrum

        Returns:
            Tuple of (classification_logits, regression_output)
        """
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_pool(x).squeeze(-1)

        # Shared representation
        shared = F.relu(self.shared_fc(x))

        # Task-specific heads
        class_out = self.class_fc(shared)
        regress_out = self.regress_fc(shared)

        return class_out, regress_out


def get_model(model_type: str, **kwargs):
    """
    Factory function to get model by type.

    Args:
        model_type: Type of model
        **kwargs: Model-specific arguments

    Returns:
        Model instance
    """
    models = {
        'cnn': SpectrumCNN,
        'resnet': SpectrumResNet,
        'regressor': SpectrumRegressor,
        'attention': AttentionSpectrumCNN,
        'multitask': MultiTaskSpectrumModel
    }

    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(models.keys())}")

    return models[model_type](**kwargs)
