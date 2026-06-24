import torch
import torch.nn as nn

from src.transformer.attention import MultiHeadSelfAttention
from src.transformer.feed_forward import FeedForwardNetwork


class TransformerEncoderBlock(nn.Module):

    def __init__(
        self,
        embed_dim,
        num_heads,
        expansion_factor=4,
        dropout=0.1
    ):

        super().__init__()

        # Multi Head Attention
        self.attention = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads
        )

        # First LayerNorm
        self.norm1 = nn.LayerNorm(
            embed_dim
        )

        # Feed Forward Network
        self.feed_forward = FeedForwardNetwork(
            embed_dim=embed_dim,
            expansion_factor=expansion_factor,
            dropout=dropout
        )

        # Second LayerNorm
        self.norm2 = nn.LayerNorm(
            embed_dim
        )

        # Dropout
        self.dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        x
    ):

        # -------------------------
        # Multi Head Attention
        # -------------------------

        attention_output = self.attention(
            x
        )

        # Residual Connection
        x = x + self.dropout(
            attention_output
        )

        # Layer Normalization
        x = self.norm1(
            x
        )

        # -------------------------
        # Feed Forward Network
        # -------------------------

        ff_output = self.feed_forward(
            x
        )

        # Residual Connection
        x = x + self.dropout(
            ff_output
        )

        # Layer Normalization
        x = self.norm2(
            x
        )
        return x


"""
x = torch.randn(
    32,
    10,
    1792
)

32  = Batch Size
10  = Frames Per Video
1792 = EfficientNet-B4 Features

"""