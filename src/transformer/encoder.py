import torch.nn as nn

from src.transformer.encoder_block import TransformerEncoderBlock
from src.transformer.positional_encoder import PositionalEncoding
from src.constants import TRANSFORMER_MAX_SEQ_LENGTH


class TransformerEncoder(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        expansion_factor: int,
        dropout: float,
        max_seq_length: int = TRANSFORMER_MAX_SEQ_LENGTH
    ):

        super().__init__()

        # Add frame position information
        self.positional_encoding = PositionalEncoding(
            embed_dim=embed_dim,
            max_seq_length=max_seq_length
        )

        # Create multiple encoder blocks
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                expansion_factor=expansion_factor,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):

        # Add positional encoding
        x = self.positional_encoding(x)

        # Pass through all encoder blocks
        for layer in self.layers:
            x = layer(x)

        return x