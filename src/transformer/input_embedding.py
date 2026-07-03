import torch
import torch.nn as nn

from src.constants import (
    TRANSFORMER_INPUT_DIM,
    TRANSFORMER_EMBEDDING_DIM
)


class InputEmbedding(nn.Module):

    def __init__(self,input_dim=TRANSFORMER_INPUT_DIM,embed_dim=TRANSFORMER_EMBEDDING_DIM):
        super().__init__()
        # Project EfficientNet features to Transformer embedding dimension
        self.projection = nn.Linear(input_dim,embed_dim)

    def forward(self, x):
        # Input Shape:
        # (Batch_Size, Sequence_Length, 1792)
        x = self.projection(x)
        # Output Shape:
        # (Batch_Size, Sequence_Length, 512)
        return x