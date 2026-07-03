import torch
import torch.nn as nn

from src.constants import (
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
        embed_dim=TRANSFORMER_EMBEDDING_DIM,
        num_heads=TRANSFORMER_NUM_HEADS,
        num_layers=TRANSFORMER_NUM_LAYERS,
        expansion_factor=TRANSFORMER_EXPANSION_FACTOR,
        dropout=TRANSFORMER_DROPOUT
    ):

        super().__init__()

        self.encoder = TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            expansion_factor=expansion_factor,
            dropout=dropout
        )
        self.input_embedding = InputEmbedding()

        # self.classifier = nn.Sequential(
        #     nn.Linear(embed_dim, CLASSIFIER_HIDDEN_DIM_1),
        #     nn.ReLU(),
        #     nn.Dropout(dropout),

        #     nn.Linear(CLASSIFIER_HIDDEN_DIM_1, CLASSIFIER_HIDDEN_DIM_2),
        #     nn.ReLU(),
        #     nn.Dropout(dropout),

        #     nn.Linear(CLASSIFIER_HIDDEN_DIM_2, CLASSIFIER_OUTPUT_DIM)
        # )

    # def forward(self, x):
    #     # x shape:
    #     # (batch_size, seq_len, embed_dim)
    #     x = self.encoder(x)
    #     # Mean Pooling
    #     x = torch.mean(x, dim=1)
    #     # Classification
    #     x = self.classifier(x)
    #     return x


    def forward(self, x):
        # EfficientNet Output
        # (Batch, Seq_Length, 1792)
        x = self.input_embedding(x)
        # (Batch, Seq_Length, 512)
        x = self.encoder(x)
        return x