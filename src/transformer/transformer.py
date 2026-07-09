import torch
import torch.nn as nn

from src.constants import (
    TRANSFORMER_INPUT_DIM,
    TRANSFORMER_EMBEDDING_DIM,
    TRANSFORMER_NUM_HEADS,
    TRANSFORMER_NUM_LAYERS,
    TRANSFORMER_EXPANSION_FACTOR,
    TRANSFORMER_DROPOUT,
)
from src.transformer.encoder import TransformerEncoder
from src.transformer.input_embedding import InputEmbedding


class DeepfakeTransformer(nn.Module):

    def __init__(
        self,
        input_dim=TRANSFORMER_INPUT_DIM,        # EfficientNet output dim (1792)
        embed_dim=TRANSFORMER_EMBEDDING_DIM,    # Transformer internal dim (512)
        num_heads=TRANSFORMER_NUM_HEADS,
        num_layers=TRANSFORMER_NUM_LAYERS,
        expansion_factor=TRANSFORMER_EXPANSION_FACTOR,
        dropout=TRANSFORMER_DROPOUT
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