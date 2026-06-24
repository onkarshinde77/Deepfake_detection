import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        embed_dim,
        num_heads
    ):

        super().__init__()

        # Example:
        # embed_dim = 1792
        # num_heads = 8

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # Dimension handled by each head
        self.head_dim = embed_dim // num_heads

        assert (
            self.head_dim * num_heads
            == embed_dim
        ), "embed_dim must be divisible by num_heads"

        # Query Linear Layer
        self.query = nn.Linear(
            embed_dim,
            embed_dim
        )

        # Key Linear Layer
        self.key = nn.Linear(
            embed_dim,
            embed_dim
        )

        # Value Linear Layer
        self.value = nn.Linear(
            embed_dim,
            embed_dim
        )

        # Final Projection Layer
        self.fc_out = nn.Linear(
            embed_dim,
            embed_dim
        )

    def forward(
        self,
        x
    ):

        # x shape:
        # (batch_size, seq_len, embed_dim)

        batch_size = x.shape[0]
        seq_len = x.shape[1]

        # Generate Query
        Q = self.query(x)

        # Generate Key
        K = self.key(x)

        # Generate Value
        V = self.value(x)

        # Split into multiple heads

        Q = Q.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        )

        K = K.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        )

        V = V.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        )

        # Rearrange dimensions

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Attention Score

        attention_score = torch.matmul(
            Q,
            K.transpose(-1, -2)
        )

        attention_score = (
            attention_score
            / (self.head_dim ** 0.5)
        )

        # Softmax

        attention_weights = F.softmax(
            attention_score,
            dim=-1
        )

        # Weighted Sum

        output = torch.matmul(
            attention_weights,
            V
        )

        # Merge Heads

        output = output.transpose(
            1,
            2
        ).contiguous()

        output = output.view(
            batch_size,
            seq_len,
            self.embed_dim
        )

        # Final Linear Projection

        output = self.fc_out(
            output
        )

        return output


"""
# for this code we need this type of input

x = torch.randn(
    32,
    10,
    1792
)

32 = Batch Size
10 = Frames Per Video
1792 = EfficientNet-B4 Features

"""