import torch
import torch.nn as nn

from src.constants import TRANSFORMER_EMBEDDING_DIM, TRANSFORMER_MAX_SEQ_LENGTH, PE_BASE_VALUE


class PositionalEncoding(nn.Module):

    def __init__(
        self,
        embed_dim=TRANSFORMER_EMBEDDING_DIM,
        max_seq_length=TRANSFORMER_MAX_SEQ_LENGTH
    ):
        super().__init__()
        
        # Create empty positional encoding matrix
        pe = torch.zeros(max_seq_length, embed_dim)
        
        # Position indices
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        
        # Frequency term
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float()
            *
            (-torch.log(torch.tensor(PE_BASE_VALUE)) / embed_dim)
        )
        
        # Even indices -> sin
        pe[:, 0::2] = torch.sin(position * div_term)

        # Odd indices -> cos
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add batch dimension
        pe = pe.unsqueeze(0)

        # Register as buffer
        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(1)
        x = (x + self.pe[:, :seq_len])
        return x