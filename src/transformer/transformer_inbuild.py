import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding
    Input : (B, Seq, Embed)
    Output: (B, Seq, Embed)
    """
    def __init__(self,embed_dim: int,max_seq_length: int,dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_seq_length,dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0,embed_dim,2,dtype=torch.float32)
            * 
            (-math.log(10000.0) / embed_dim)
        )
        pe = torch.zeros(max_seq_length, embed_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("positional_encoding", pe)

    def forward(self, x):
        x = x + self.positional_encoding[:, :x.size(1)]
        return self.dropout(x)


class DeepfakeTransformer(nn.Module):

    def __init__(self,
        input_dim: int,
        embed_dim: int,
        max_seq_length: int,
        num_heads: int,
        num_layers: int,
        expansion_factor: int,
        dropout: float
    ):
        super().__init__()

        # Feature Projection
        self.input_projection = nn.Linear(input_dim,embed_dim)
        # Positional Encoding
        self.position_encoding = PositionalEncoding(
            embed_dim=embed_dim,
            max_seq_length=max_seq_length,
            dropout=dropout
        )

        # Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * expansion_factor,
            dropout=dropout,
            activation="gelu",
            batch_first=True,   # Using batch_first allows the Transformer to directly accept this layout without requiring tensor permutations.
            norm_first=True     # When norm_first is enabled, normalization occurs before these operations.
        )

        # Transformer Encoder
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )
        self.layer_norm = nn.LayerNorm(embed_dim) # Final Layer Normalization
 
    def forward(self, x):
        """
        Input:
            x : (Batch, Seq, input_dim)
        Example:
            (2,32,1792)
        Output:
            (Batch, Seq, embed_dim)
        Example:
            (2,32,512)
        """
        x = self.input_projection(x) # Project Features
        x = self.position_encoding(x) # Add Positional Encoding
        x = self.transformer_encoder(x) # Transformer Encoder
        x = self.layer_norm(x) # Layer Normalization

        return x