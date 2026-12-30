"""Radar return tokens."""
import math
from typing import NamedTuple
import torch
from torch import nn


class RadarReturns(NamedTuple):
    tokens: torch.Tensor   # (B, R, C)
    valid: torch.Tensor    # (B, R) bool
    u: torch.Tensor        # (B, R) image column in pixels
    z: torch.Tensor        # (B, R) camera-Z in metres


class RadarReturnEncoder(nn.Module):
    """Embeds every return from its depth, ray direction and local support, then mixes returns with a summary token."""

    def __init__(self, channels=128, heads=4, ffn_channels=256, layers=1, frequencies=(1, 2, 4, 8),
                 min_depth=0.5, max_depth=120.0, support_lateral_m=2.0, support_log_depth=0.05):
        super().__init__()
        self.frequencies = tuple(frequencies)
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)
        self.log_min = math.log(min_depth)
        self.span = math.log(max_depth / min_depth)
        self.support_lateral_m, self.support_log_depth = support_lateral_m, support_log_depth
        self.embed = nn.Sequential(nn.Linear(3 + 4 * len(self.frequencies), channels), nn.SiLU(),
                                   nn.Linear(channels, channels))
        self.summary_token = nn.Parameter(torch.zeros(1, 1, channels))
        layer = nn.TransformerEncoderLayer(channels, heads, ffn_channels, dropout=0., batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, points, point_mask, intrinsics):
        """points (B, N, 3) = (u, v, camera-Z in m); point_mask (B, N); intrinsics (B, 3, 3)."""
        mask = (point_mask.bool() & torch.isfinite(points).all(-1)
                & (points[..., 2] > self.min_depth) & (points[..., 2] <= self.max_depth))
        b = points.shape[0]
        k = intrinsics.float()
        r = int(mask.sum(1).max().clamp_min(1))
        order = mask.float().argsort(dim=1, descending=True, stable=True)[:, :r]
        pts = torch.nan_to_num(points.float().gather(1, order[..., None].expand(-1, -1, points.shape[-1])))
        valid = mask.gather(1, order)
        u = pts[..., 0]
        z = pts[..., 2].clamp(self.min_depth, self.max_depth)
        x = (u - k[:, 0, 2, None]) / k[:, 0, 0, None]
        l = 2 * (z.log() - self.log_min) / self.span - 1
        pair = valid[:, :, None] & valid[:, None, :]
        lateral = (x[:, :, None] - x[:, None, :]).abs() * torch.minimum(z[:, :, None], z[:, None, :])
        close = ((lateral < self.support_lateral_m)
                 & ((z[:, :, None].log() - z[:, None, :].log()).abs() < self.support_log_depth) & pair)
        support = (close.float().sum(2) - valid.float()).clamp_min(0).log1p()
        f = [l, x, support]
        for n in self.frequencies:
            f += [torch.sin(math.pi * n * l), torch.cos(math.pi * n * l),
                  torch.sin(2 * math.pi * n * x), torch.cos(2 * math.pi * n * x)]
        t = self.embed(torch.stack(f, -1))
        t = torch.cat([self.summary_token.expand(b, -1, -1).to(t.dtype), t], 1)
        keep = torch.cat([valid.new_ones(b, 1), valid], 1)
        t = self.mixer(t, src_key_padding_mask=~keep)
        return RadarReturns(t[:, 1:], valid, u, z)
