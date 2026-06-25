import torch
import torch.nn as nn
import timm

from src.transformer.transformer_classifier import DeepfakeTransformer


class DeepfakeDetector(nn.Module):

    def __init__(
        self,
        sequence_length=10,
        embed_dim=1792
    ):

        super().__init__()

        # EfficientNet-B4 Feature Extractor
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            num_classes=0
        )

        self.transformer = DeepfakeTransformer(
            embed_dim=embed_dim,
            num_heads=8,
            num_layers=4,
            expansion_factor=4,
            dropout=0.1
        )

    def forward(self, x):

        # x shape:
        # (batch_size, seq_len, 3, 380, 380)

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
        # (batch_size * seq_len, 1792)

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