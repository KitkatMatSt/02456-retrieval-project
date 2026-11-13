import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, emb_dim: int, hidden_dim: int, n_heads: int):
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads  # d_k

        # Linear projections for Q, K, V: emb_dim -> hidden_dim
        self.W_q = nn.Linear(emb_dim, hidden_dim)
        self.W_k = nn.Linear(emb_dim, hidden_dim)
        self.W_v = nn.Linear(emb_dim, hidden_dim)
        # Output projection after concatenating all heads: hidden_dim -> emb_dim
        self.W_o = nn.Linear(hidden_dim, emb_dim)

        # Cache attention weights for visualization (Goal 4.6)
        self.latest_attn_weights = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # x: (B, L, emb_dim)
        B, L, _ = x.shape

        # 1. Linear projection and split into heads: (B, L, hidden_dim) -> (B, n_heads, L, head_dim)
        Q = self.W_q(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        # 2. Scaled dot-product attention scores: (B, n_heads, L, L)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / sqrt(self.head_dim)

        if mask is not None:
            # mask shape is expected to be (B, L), where 1/True = valid token and 0/False = padding
            expanded_mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            scores = scores.masked_fill(expanded_mask == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        self.latest_attn_weights = attn_weights.detach()

        # 3. Weighted sum of values and head concatenation: (B, n_heads, L, head_dim) -> (B, L, hidden_dim)
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(B, L, self.hidden_dim)

        # 4. Project back to emb_dim
        return self.W_o(context)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, emb_dim: int, hidden_dim: int, n_heads: int, feed_forward_dim: int):
        super().__init__()
        self.mhsa = MultiHeadSelfAttention(emb_dim, hidden_dim, n_heads)
        self.norm1 = nn.LayerNorm(emb_dim)
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, feed_forward_dim),
            nn.GELU(),
            nn.Linear(feed_forward_dim, emb_dim),
        )
        self.norm2 = nn.LayerNorm(emb_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Sub-layer 1: Multi-Head Attention + Add & Norm
        x = self.norm1(x + self.mhsa(x, mask=mask))
        # Sub-layer 2: Feed-Forward Network + Add & Norm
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

    def get_attention_maps(self) -> list[torch.Tensor]:
        """
        Extract attention matrices [(B, n_heads, L, L), ...] from each layer for visualization (Goal 4.6).
        """
        return [layer.mhsa.latest_attn_weights for layer in self.model]


if __name__ == "__main__":
    # Standalone testbench for debugging
    B, L, D, H_dim, FFN, Heads, Layers = 2, 10, 32, 64, 128, 4, 2
    x = torch.randn(B, L, D)

    encoder = TransformerEncoder(
        n_layers=Layers,
        n_heads=Heads,
        emb_dim=D,
        hidden_dim=H_dim,
        feed_forward_dim=FFN,
    )
    out = encoder(x)
    attn_maps = encoder.get_attention_maps()

    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")               # Expected: (2, 32)
    print(f"Layers count: {len(attn_maps)}")          # Expected: 2
    print(f"Attn shape:   {attn_maps[0].shape}")      # Expected: (2, 4, 10, 10)