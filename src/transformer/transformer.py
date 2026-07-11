import torch
import torch.nn as nn

import torch.nn as nn

from src.transformer.encoder import TransformerEncoder
from src.transformer.input_embedding import InputEmbedding


class DeepfakeTransformer(nn.Module):

    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        max_seq_length: int,
        num_heads: int,
        num_layers: int,
        expansion_factor: int,
        dropout: float
    ):

        super().__init__()

        # Project EfficientNet features (input_dim) → Transformer dim (embed_dim).
        # Both dims are passed explicitly so this always matches what the caller
        # configured — no accidental use of hardcoded constant defaults.
        self.input_embedding = InputEmbedding(
            input_dim=input_dim,
            embed_dim=embed_dim
        )

        # Encoder is built with embed_dim (512), matching the projected output.
        self.encoder = TransformerEncoder(
            embed_dim=embed_dim,
            max_seq_length=max_seq_length,
            num_heads=num_heads,
            num_layers=num_layers,
            expansion_factor=expansion_factor,
            dropout=dropout
        )

    def forward(self, x):
        # x: (Batch, Seq_Length, input_dim=1792)  — raw EfficientNet features
        x = self.input_embedding(x)
        # x: (Batch, Seq_Length, embed_dim=512)   — projected
        x = self.encoder(x)
        # x: (Batch, Seq_Length, embed_dim=512)   — encoded
        return x