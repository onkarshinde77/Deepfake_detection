import torch.nn as nn


class InputEmbedding(nn.Module):

    def __init__(self, input_dim: int, embed_dim: int):
        super().__init__()
        # Project EfficientNet features (input_dim=1792) to Transformer embedding dimension (embed_dim=512)
        self.projection = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        # Input Shape:
        # (Batch_Size, Sequence_Length, input_dim)
        x = self.projection(x)
        # Output Shape:
        # (Batch_Size, Sequence_Length, embed_dim)
        return x