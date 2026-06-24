import torch
import torch.nn as nn


class FeedForwardNetwork(nn.Module):

    def __init__(
        self,
        embed_dim,
        expansion_factor=4,
        dropout=0.1
    ):

        super().__init__()

        # Example:
        # embed_dim = 1792
        # hidden_dim = 1792 * 4 = 7168

        hidden_dim = (
            embed_dim
            * expansion_factor
        )

        self.ffn = nn.Sequential(

            # Expand features
            nn.Linear(
                embed_dim,
                hidden_dim
            ),

            # Non-linearity
            nn.GELU(),

            # Regularization
            nn.Dropout(
                dropout
            ),

            # Compress back
            nn.Linear(
                hidden_dim,
                embed_dim
            )
        )

    def forward(
        self,
        x
    ):

        return self.ffn(x)


"""
Sample Input:
x = torch.randn(
    32,
    10,
    1792
)

(Batch_Size, Seq_Length, Embed_Dim)

(32, 10, 1792)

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