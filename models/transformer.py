"""Generic Transformer building blocks. They work on (batch, sequence, d) and know nothing
about time or channels: models/encoder.py decides what a "sequence" is by reshaping.
"""
import torch
import torch.nn.functional as F
from torch import nn


class RotaryEmbedding(nn.Module):
    """RoPE (Su et al., 2021): rotate pairs of dimensions of q and k by an angle proportional
    to the token's position. The dot product q·k then depends only on the distance between
    the two positions, not on where they are in the window.

    Positions may be fractional (e.g. a telecommand 3 minutes into an 8-minute patch).
    """

    def __init__(self, head_dim: int, base: float = 10_000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        # One frequency per pair of dimensions: fast rotations first, slow ones last.
        inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: (..., seq, head_dim); positions: (seq,) or broadcastable to (..., seq)."""
        angles = positions.to(x.dtype)[..., None] * self.inv_freq      # (..., seq, head_dim/2)
        cos, sin = angles.cos(), angles.sin()
        x1, x2 = x[..., 0::2], x[..., 1::2]                              # the two halves of each pair
        rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return rotated.flatten(-2)                                       # back to (..., seq, head_dim)


class MultiHeadAttention(nn.Module):
    """Standard multi-head self-attention on (batch, seq, d), optionally causal and with RoPE."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, rope: bool = False):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} is not divisible by n_heads={n_heads}")
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)      # Q, K and V in one matrix
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.rope = RotaryEmbedding(self.head_dim) if rope else None

    def forward(self, x: torch.Tensor, causal: bool = False,
                positions: torch.Tensor | None = None) -> torch.Tensor:
        b, s, d = x.shape
        # (b, s, 3d) -> 3 x (b, heads, s, head_dim)
        q, k, v = self.qkv(x).view(b, s, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if self.rope is not None:
            pos = positions if positions is not None else torch.arange(s, device=x.device)
            q, k = self.rope(q, pos), self.rope(k, pos)
        # softmax(q·kᵀ / sqrt(head_dim)) @ v, with -inf above the diagonal when causal.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(b, s, d)           # merge heads: concatenate, not add
        return self.out(y)


class FeedForward(nn.Module):
    """Per-token 2-layer network: d -> mult*d -> d. Tokens do not interact here."""

    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, mult * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(mult * d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionSublayer(nn.Module):
    """Pre-norm residual attention: x + attention(LayerNorm(x))."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, rope: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout, rope)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, causal: bool = False, positions=None):
        return x + self.drop(self.attn(self.norm(x), causal=causal, positions=positions))


class FeedForwardSublayer(nn.Module):
    """Pre-norm residual feed-forward: x + ffn(LayerNorm(x))."""

    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.ffn(self.norm(x)))
