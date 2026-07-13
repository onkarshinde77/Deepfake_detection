import torch
import torch.nn as nn
import timm

from src.transformer.transformer import DeepfakeTransformer


class DeepfakeModel(nn.Module):
    # Initialize complete Deepfake Detection model.
    def __init__(
        self,
        efficientnet_model_name: str,
        feature_dimension: int,             # EfficientNet output dim (1792)
        transformer_embedding_dimension: int,
        transformer_max_seq_length: int,
        transformer_number_of_heads: int,
        transformer_number_of_layers: int,
        transformer_expansion_factor: int,
        transformer_dropout: float,
        classifier_hidden_dim_1: int,
        classifier_hidden_dim_2: int,
        number_of_classes: int
    ):
        super().__init__()

        # Initialize EfficientNet backbone WITHOUT downloading weights.
        # Weights are always loaded explicitly from the artifact path
        # via load_backbone_weights() — never via timm's built-in download.
        self.backbone = timm.create_model(
            model_name=efficientnet_model_name,
            pretrained=False,
            num_classes=0
        )

        # Initialize Transformer.
        # feature_dimension (1792) → input_dim  (EfficientNet output)
        self.transformer = DeepfakeTransformer(
            input_dim=feature_dimension,
            embed_dim=transformer_embedding_dimension,
            max_seq_length=transformer_max_seq_length,
            num_heads=transformer_number_of_heads,
            num_layers=transformer_number_of_layers,
            expansion_factor=transformer_expansion_factor,
            dropout=transformer_dropout
        )

        # Temporal attention operates on transformer OUTPUT dim.
        self.temporal_attention = nn.Sequential(
            nn.Linear(transformer_embedding_dimension, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)
        )

        # Classifier also operates on transformer OUTPUT dim.
        self.classifier = nn.Sequential(
            nn.Linear(transformer_embedding_dimension, classifier_hidden_dim_1),
            nn.BatchNorm1d(classifier_hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(transformer_dropout),
            nn.Linear(classifier_hidden_dim_1, classifier_hidden_dim_2),
            nn.BatchNorm1d(classifier_hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(transformer_dropout),
            nn.Linear(classifier_hidden_dim_2, classifier_hidden_dim_2 // 2),
            nn.BatchNorm1d(classifier_hidden_dim_2 // 2),
            nn.ReLU(),
            nn.Dropout(transformer_dropout * 0.5),
            nn.Linear(classifier_hidden_dim_2 // 2, number_of_classes)
        )

    # Load backbone weights from a given file path.
    def load_backbone_weights(self, weight_file_path):
        state_dict = torch.load(weight_file_path, map_location="cpu")
        self.backbone.load_state_dict(state_dict)

    # Extract EfficientNet features from every frame.
    def extract_frame_features(self, x):
        batch_size, sequence_length, channels, height, width = x.shape
        x = x.view(batch_size * sequence_length, channels, height, width)
        x = self.backbone(x)
        x = x.view(batch_size, sequence_length, -1)
        return x

    # Aggregate temporal features using attention.
    def aggregate_temporal_features(self, transformer_features):
        temporal_weights = self.temporal_attention(transformer_features)
        aggregated_features = torch.sum(transformer_features * temporal_weights, dim=1)
        return aggregated_features

    # Execute forward propagation.
    def forward(self, x):
        frame_features = self.extract_frame_features(x)
        # print("Frame Features:", frame_features.shape)
        transformer_features = self.transformer(frame_features)
        # print("Transformer Features:", transformer_features.shape)
        aggregated_features = self.aggregate_temporal_features(transformer_features)
        logits = self.classifier(aggregated_features)
        return logits