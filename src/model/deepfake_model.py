import torch
import torch.nn as nn
import timm

from src.constants import (
    CLASSIFIER_HIDDEN_DIM_1,
    CLASSIFIER_HIDDEN_DIM_2,
    NUMBER_OF_CLASSES
)
from src.transformer.transformer import DeepfakeTransformer


class DeepfakeModel(nn.Module):
    """
    Deepfake Detection Model using EfficientNet + Transformer Architecture.
    
    Pipeline:
    1. Extract frame features: 32 video frames → 32 × 1792-dim vectors (EfficientNet-B4)
    2. Temporal modeling: Transformer with multi-head attention captures sequential patterns
       - Eye blinking patterns
       - Face geometry changes
       - Mouth movement sequences
       - Unnatural facial transitions
    3. Temporal aggregation: Intelligent pooling combines all 32 frames' temporal context
    4. Classification: Deep classifier detects deepfake indicators
    """

    def __init__(
        self,
        efficientnet_model_name: str,
        use_pretrained_weights: bool,
        feature_dimension: int,
        transformer_number_of_heads: int,
        transformer_number_of_layers: int,
        transformer_feedforward_dimension: int,
        transformer_dropout: float,
        number_of_classes: int
    ):
        super().__init__()

        # Initialize EfficientNet backbone for per-frame feature extraction
        self.backbone = timm.create_model(
            model_name=efficientnet_model_name,
            pretrained=use_pretrained_weights,
            num_classes=0  # Remove classification head, use features only
        )

        # Initialize Transformer for temporal sequence modeling
        # Learns relationships between frames to detect synthetic patterns
        self.transformer = DeepfakeTransformer(
            embed_dim=feature_dimension,
            num_heads=transformer_number_of_heads,
            num_layers=transformer_number_of_layers,
            expansion_factor=(
                transformer_feedforward_dimension //
                feature_dimension
            ),
            dropout=transformer_dropout
        )

        self.feature_dimension = feature_dimension
        self.transformer_dropout = transformer_dropout

        # Temporal Aggregation: Multi-scale feature fusion
        # Combines early (local) and late (global) temporal context
        self.temporal_attention = nn.Sequential(
            nn.Linear(feature_dimension, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)  # Weights for each frame
        )

        # Enhanced Classifier: Deep architecture to learn complex deepfake patterns
        # Input: Combined temporal features (feature_dimension)
        # Output: Binary classification (deepfake vs real)
        self.classifier = nn.Sequential(
            # Layer 1: Initial dimension reduction with normalization
            nn.Linear(feature_dimension, CLASSIFIER_HIDDEN_DIM_1),
            nn.BatchNorm1d(CLASSIFIER_HIDDEN_DIM_1),
            nn.ReLU(),
            nn.Dropout(transformer_dropout),

            # Layer 2: Mid-level feature extraction
            nn.Linear(CLASSIFIER_HIDDEN_DIM_1, CLASSIFIER_HIDDEN_DIM_2),
            nn.BatchNorm1d(CLASSIFIER_HIDDEN_DIM_2),
            nn.ReLU(),
            nn.Dropout(transformer_dropout),

            # Layer 3: Additional depth for pattern recognition
            nn.Linear(CLASSIFIER_HIDDEN_DIM_2, CLASSIFIER_HIDDEN_DIM_2 // 2),
            nn.BatchNorm1d(CLASSIFIER_HIDDEN_DIM_2 // 2),
            nn.ReLU(),
            nn.Dropout(transformer_dropout * 0.5),

            # Output Layer: Binary classification (deepfake=1, real=0)
            nn.Linear(CLASSIFIER_HIDDEN_DIM_2 // 2, number_of_classes)
        )

        self.number_of_classes = number_of_classes

    def extract_frame_features(self, x):
        """
        Extract EfficientNet-B4 features from each frame independently.
        
        Args:
            x: (batch_size, sequence_length=32, channels=3, height, width)
        
        Returns:
            Frame features: (batch_size, sequence_length=32, feature_dimension=1792)
        
        Process:
            - Merge batch and sequence: (batch*seq, 3, h, w)
            - Pass through EfficientNet-B4
            - Restore sequence dimension: (batch, seq, features)
        """
        batch_size, sequence_length, channels, height, width = x.shape

        # Merge batch and sequence dimensions for efficient processing
        x = x.view(
            batch_size * sequence_length,
            channels,
            height,
            width
        )

        # Extract spatial features from each frame
        x = self.backbone(x)

        # Restore sequence dimension
        # Now shape: (batch_size, sequence_length, 1792)
        x = x.view(
            batch_size,
            sequence_length,
            -1
        )

        return x

    def aggregate_temporal_features(self, transformer_output):
        """
        Intelligent temporal aggregation combining all frame outputs.
        
        Args:
            transformer_output: (batch_size, sequence_length=32, feature_dimension=1792)
        
        Returns:
            Aggregated features: (batch_size, feature_dimension=1792)
        
        Strategy:
            Uses learned attention weights to combine frames:
            - Early frames capture initial face dynamics
            - Mid frames capture transitions
            - Late frames capture stabilization/correction attempts
            
            Weighted sum gives higher importance to frames with strongest
            deepfake indicators (unnatural transitions, artifacts, etc.)
        """
        batch_size, seq_len, feat_dim = transformer_output.shape

        # Compute attention weights for each frame
        # Shape: (batch_size, sequence_length, 1)
        temporal_weights = self.temporal_attention(transformer_output)

        # Apply weights: weighted average of all frames
        # Shape: (batch_size, 1, feature_dimension)
        weighted_output = torch.sum(
            transformer_output * temporal_weights,
            dim=1
        )

        return weighted_output

    def forward(self, x):
        """
        Complete forward pass: frame features → temporal modeling → deepfake classification.
        
        Args:
            x: (batch_size, sequence_length=32, channels=3, height, width)
                Batch of video clips with 32 frames each
        
        Returns:
            Predictions: (batch_size, number_of_classes)
                logits for deepfake vs real classification
        
        Pipeline:
            1. Extract features: 32 × (224, 224, 3) → 32 × 1792-dim vectors
            2. Temporal modeling: Transformer learns frame-to-frame patterns
            3. Temporal pooling: Weighted aggregation of 32 frames
            4. Classification: Deep network predicts deepfake probability
        """
        # Step 1: Extract frame features from all 32 frames
        # Output: (batch_size, 32, 1792)
        frame_features = self.extract_frame_features(x)

        # Step 2: Apply Transformer for temporal sequence modeling
        # Learns relationships between frames to detect:
        # - Eye blinking continuity
        # - Face geometry consistency
        # - Mouth movement smoothness
        # - Unnatural transitions (deepfake artifacts)
        # Output: (batch_size, 32, 1792)
        temporal_features = self.transformer(frame_features)

        # Step 3: Aggregate temporal features using learned attention
        # Combines all 32 frames with learned importance weights
        # Output: (batch_size, 1792)
        aggregated_features = self.aggregate_temporal_features(temporal_features)

        # Step 4: Classification
        # Deep network processes temporal features to detect deepfake
        # Output: (batch_size, number_of_classes=2)
        logits = self.classifier(aggregated_features)

        return logits