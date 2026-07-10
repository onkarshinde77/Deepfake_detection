import torch.nn as nn

from src.transformer.attention import MultiHeadSelfAttention
from src.transformer.feed_forward import FeedForwardNetwork


class TransformerEncoderBlock(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        expansion_factor: int,
        dropout: float
    ):

        super().__init__()

        # Multi Head Attention
        self.attention = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads
        )

        # First LayerNorm
        self.norm1 = nn.LayerNorm(embed_dim)

        # Feed Forward Network
        self.feed_forward = FeedForwardNetwork(
            embed_dim=embed_dim,
            expansion_factor=expansion_factor,
            dropout=dropout
        )

        # Second LayerNorm
        self.norm2 = nn.LayerNorm(embed_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    # Multi Head Attention
    def forward(self, x):
        attention_output = self.attention(x)
        x = x + self.dropout(attention_output)  # Residual Connection
        x = self.norm1(x)                       # Layer Normalization
        ff_output = self.feed_forward(x)        # Feed Forward Network
        x = x + self.dropout(ff_output)         # Residual Connection
        x = self.norm2(x)                       # Layer Normalization
        return x


"""
x = torch.randn(
    32,
    10,
    512
)

32  = Batch Size
10  = Frames Per Video
512 = Transformer Embedding Dim

"""