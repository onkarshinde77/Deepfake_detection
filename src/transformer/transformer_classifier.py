import torch
import torch.nn as nn

from src.transformer.encoder import TransformerEncoder


class DeepfakeTransformer(nn.Module):

    def __init__(
        self,
        embed_dim=1792,
        num_heads=8,
        num_layers=4,
        expansion_factor=4,
        dropout=0.1
    ):

        super().__init__()

        self.encoder = TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            expansion_factor=expansion_factor,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 1)
        )

    def forward(self, x):

        # x shape:
        # (batch_size, seq_len, embed_dim)

        x = self.encoder(x)

        # Mean Pooling
        x = torch.mean(x, dim=1)

        # Classification
        x = self.classifier(x)

        return x