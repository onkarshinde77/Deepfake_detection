import torch
import torch.nn as nn
import timm

from src.transformer.transformer import DeepfakeTransformer


class DeepfakeModel(nn.Module):

    # Initialize complete DeepFake Detection model.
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

        # Initialize EfficientNet backbone.
        self.backbone = timm.create_model(
            model_name=efficientnet_model_name,
            pretrained=use_pretrained_weights,
            num_classes=0
        )

        # Initialize Transformer.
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

        # Initialize classifier.
        self.classifier = nn.Sequential(
            nn.Linear(
                feature_dimension,
                512
            ),
            nn.ReLU(),
            nn.Dropout(
                transformer_dropout
            ),
            nn.Linear(
                512,
                number_of_classes
            )
        )
        # Extract EfficientNet features from every frame.
    def extract_frame_features(self, x):

        batch_size, sequence_length, channels, height, width = x.shape

        x = x.view(
            batch_size * sequence_length,
            channels,
            height,
            width
        )

        x = self.backbone(x)

        x = x.view(
            batch_size,
            sequence_length,
            -1
        )

        return x

    # Forward propagation.
    def forward(self, x):

        x = self.extract_frame_features(x)

        x = self.transformer(x)

        if x.dim() == 3:
            x = x[:, 0, :]

        x = self.classifier(x)

        return x