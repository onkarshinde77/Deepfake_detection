import torch.nn as nn


class FeedForwardNetwork(nn.Module):

    def __init__(self, embed_dim: int, expansion_factor: int, dropout: float):

        super().__init__()

        hidden_dim = embed_dim * expansion_factor
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),  # Expand features
            nn.GELU(),                         # Non-linearity
            nn.Dropout(dropout),               # Regularization
            nn.Linear(hidden_dim, embed_dim)   # Compress back
        )

    def forward(self, x):
        return self.ffn(x)


"""
Sample Input:
x = torch.randn(
    32,
    10,
    512
)

(Batch_Size, Seq_Length, Embed_Dim)

(32, 10, 512)

"""

"""
---------- Transformer Encoder Block Structure ------------
# Feed Forward learns:

# Feature Transformation
# Pattern Extraction
# Higher-Level Representations


Input
↓
Multi Head Attention
↓
Add & LayerNorm
↓
Feed Forward Network
↓
Add & LayerNorm
↓
Output

"""