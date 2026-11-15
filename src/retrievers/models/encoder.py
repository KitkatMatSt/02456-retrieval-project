import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, emb_dim, hidden_dim, n_heads):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        self.W_q = nn.Linear(emb_dim, hidden_dim)
        self.W_k = nn.Linear(emb_dim, hidden_dim)
        self.W_v = nn.Linear(emb_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, emb_dim)

        self.attn_weights = None

    def forward(self, x, mask=None):
        B, L, _ = x.shape

        Q = self.W_q(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / sqrt(self.head_dim)

        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        self.attn_weights = attn.detach()

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, L, self.hidden_dim)

        return self.W_o(out)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, emb_dim, hidden_dim, n_heads, feed_forward_dim):
        super().__init__()
        self.mhsa = MultiHeadSelfAttention(emb_dim, hidden_dim, n_heads)
        self.norm1 = nn.LayerNorm(emb_dim)
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, feed_forward_dim),
            nn.GELU(),
            nn.Linear(feed_forward_dim, emb_dim),
        )
        self.norm2 = nn.LayerNorm(emb_dim)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.mhsa(x, mask=mask))
        x = self.norm2(x + self.ffn(x))
        return x


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        n_layers: int,
        n_heads: int,
        emb_dim: int,
        hidden_dim: int,
        feed_forward_dim: int,
        cfg=None,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.cfg = cfg
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.model = nn.ModuleList([
            TransformerEncoderBlock(
                emb_dim=self.emb_dim,
                hidden_dim=self.hidden_dim,
                n_heads=self.n_heads,
                feed_forward_dim=self.feed_forward_dim,
            )
            for _ in range(self.n_layers)
        ])

    def pool(self, x: torch.Tensor) -> torch.Tensor:
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension.
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        pooling_type = self.cfg.model.pooling_type if self.cfg is not None else 'mean'

        if pooling_type == 'cls':
            return x[:, 0, :]
        elif pooling_type == 'max':
            return torch.max(x, dim=1).values
        elif pooling_type == 'mean':
            return torch.mean(x, dim=1)
        else:
            raise ValueError(f"Unknown pooling_type: {pooling_type}")

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Run a forward pass on the model.
        """
        for layer in self.model:
            x = layer(x, mask=mask)
        return self.pool(x)

    def get_attention_maps(self):
        return [layer.mhsa.attn_weights for layer in self.model]