import torch
import torch.nn as nn
import timm

from src.constants import (
    BACKBONE_MODEL_NAME,
    BACKBONE_OUTPUT_FEATURES,
    TRANSFORMER_EMBEDDING_DIM,
    TRANSFORMER_NUM_HEADS,
    TRANSFORMER_NUM_LAYERS,
    TRANSFORMER_EXPANSION_FACTOR,
    TRANSFORMER_DROPOUT,
    SEQUENCE_LENGTH,
    FACE_IMAGE_HEIGHT,
    FACE_IMAGE_WIDTH
)
from src.transformer.transformer_classifier import DeepfakeTransformer


class DeepfakeDetector(nn.Module):

    def __init__(
        self,
        sequence_length=SEQUENCE_LENGTH,
        embed_dim=TRANSFORMER_EMBEDDING_DIM,
        num_heads=TRANSFORMER_NUM_HEADS,
        num_layers=TRANSFORMER_NUM_LAYERS,
        backbone_model_name=BACKBONE_MODEL_NAME
    ):

        super().__init__()

        # EfficientNet-B4 Feature Extractor
        self.backbone = timm.create_model(
            backbone_model_name,
            pretrained=True,
            num_classes=0
        )

        self.transformer = DeepfakeTransformer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            expansion_factor=TRANSFORMER_EXPANSION_FACTOR,
            dropout=TRANSFORMER_DROPOUT
        )

    def forward(self, x):

        # x shape:
        # (batch_size, seq_len, 3, height, width)

        batch_size, seq_len, c, h, w = x.shape

        # Merge batch and sequence dimension
        x = x.view(
            batch_size * seq_len,
            c,
            h,
            w
        )

        # Extract EfficientNet Features
        x = self.backbone(x)

        # Shape:
        # (batch_size * seq_len, embed_dim)

        # Restore sequence dimension
        x = x.view(
            batch_size,
            seq_len,
            -1
        )

        # Transformer
        x = self.transformer(x)

        return x


"""
Input example:
x = torch.randn(
    4,
    10,
    3,
    380,
    380
)

4 = Batch Size
10 = Frames Per Video
3 = RGB Channels
380 x 380 = Face Image
    
"""