"""Two-axis Transformer encoder for multichannel telemetry (see docs/architecture.md).

Input  x:        (B, C, T*P) or (B, C, T, P)   raw normalised values, P = 16 steps per patch
       observed: same shape, optional          True where the value was really measured
Output z:        (B, C, T, d_model)            one vector per channel and patch

Causal in time: z[:, :, t] depends only on patches 0..t of the same window (all channels).
Shared by the forecaster and the JEPA; only the head on top differs.
"""
import torch
from torch import nn

from data.grid import PATCH
from models.transformer import AttentionSublayer, FeedForwardSublayer


class TwoAxisLayer(nn.Module):
    """One layer: time attention and channel attention (in the given order), then feed-forward."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, order: str = "time_first",
                 ffn_mult: int = 4):
        super().__init__()
        if order not in ("time_first", "channel_first"):
            raise ValueError(f"order must be 'time_first' or 'channel_first', got {order!r}")
        self.order = order
        self.time_attn = AttentionSublayer(d_model, n_heads, dropout, rope=True)
        self.channel_attn = AttentionSublayer(d_model, n_heads, dropout, rope=False)
        self.ffn = FeedForwardSublayer(d_model, ffn_mult, dropout)

    def _time(self, z, positions):
        b, c, t, d = z.shape
        y = self.time_attn(z.reshape(b * c, t, d), causal=True, positions=positions)  # rows
        return y.reshape(b, c, t, d)

    def _channel(self, z):
        b, c, t, d = z.shape
        y = z.transpose(1, 2).reshape(b * t, c, d)            # columns: one sequence per patch
        y = self.channel_attn(y, causal=False)                # same moment: no mask, no positions
        return y.reshape(b, t, c, d).transpose(1, 2)

    def forward(self, z: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.order == "time_first":
            z = self._channel(self._time(z, positions))
        else:
            z = self._time(self._channel(z), positions)
        return self.ffn(z)


class TwoAxisEncoder(nn.Module):
    def __init__(self, n_channels: int, patch_len: int = PATCH, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 4, dropout: float = 0.0, order: str = "time_first",
                 use_observed: bool = True):
        super().__init__()
        self.patch_len, self.d_model, self.use_observed = patch_len, d_model, use_observed
        # A patch's 16 values (and, optionally, its 16 observed flags) -> one d_model vector.
        self.patch_embed = nn.Linear(patch_len * (2 if use_observed else 1), d_model)
        self.channel_embed = nn.Embedding(n_channels, d_model)
        self.layers = nn.ModuleList(TwoAxisLayer(d_model, n_heads, dropout, order)
                                    for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T*P) -> (B, C, T, P). Already-patched input is returned as is."""
        if x.dim() == 4:
            return x
        b, c, n = x.shape
        if n % self.patch_len:
            raise ValueError(f"window length {n} is not a multiple of the patch length {self.patch_len}")
        return x.reshape(b, c, n // self.patch_len, self.patch_len)

    def forward(self, x: torch.Tensor, observed: torch.Tensor | None = None,
                positions: torch.Tensor | None = None) -> torch.Tensor:
        """positions: (T,) patch positions for RoPE; default 0..T-1 (only distances matter)."""
        x = self.patchify(x)
        b, c, t, _ = x.shape
        if self.use_observed:
            obs = torch.ones_like(x) if observed is None else self.patchify(observed).to(x.dtype)
            x = torch.cat([x, obs], dim=-1)                                   # (B, C, T, 2P)
        z = self.patch_embed(x)                                               # (B, C, T, d)
        z = z + self.channel_embed.weight[None, :c, None, :]                  # which channel
        if positions is None:
            positions = torch.arange(t, device=x.device)
        for layer in self.layers:
            z = layer(z, positions)
        return self.norm(z)


if __name__ == "__main__":
    # Shape walk-through:  uv run python -m models.encoder
    enc = TwoAxisEncoder(n_channels=6)
    x = torch.randn(32, 6, 180 * PATCH)
    print(f"parameters: {sum(p.numel() for p in enc.parameters()):,}")
    print(f"input  x {tuple(x.shape)}  -> patches {tuple(enc.patchify(x).shape)}")
    with torch.no_grad():
        z = enc(x)
    print(f"output z {tuple(z.shape)}")
