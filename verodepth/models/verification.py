"""Multi-scale belief verification on a depth-column grid.

The grid has one row per depth bin (log camera-Z) and one column per image column of the current feature scale.
Visual evidence is lifted into it by the current belief; radar returns are organised into it by their measured
camera-Z and image column. A grid network compares both and produces a logit correction for every pixel's belief.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

from .layers import conv2d_contiguous


class GridBlock(nn.Module):
    """Pre-activation residual block; dilations are (depth bins, image columns)."""

    def __init__(self, channels, dilation):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)

    def forward(self, x):
        x = x.contiguous()
        y = conv2d_contiguous(self.conv1, F.relu(self.norm1(x)))
        return x + conv2d_contiguous(self.conv2, F.relu(self.norm2(y)))


class BeliefVerification(nn.Module):
    def __init__(self, channels, bins=128, grid_channels=64, query_channels=16, token_channels=128,
                 elevation_knots=21, elevation_range=(-8.0, 6.0), dilations=((1, 1), (2, 1), (4, 1), (1, 2))):
        super().__init__()
        self.bins, self.grid_channels, self.query_channels = bins, grid_channels, query_channels
        self.elevation_range = tuple(float(v) for v in elevation_range)
        self.surface = nn.Conv2d(channels, 1, 1)
        self.lift = nn.Conv2d(channels, grid_channels, 1)
        self.return_embed = nn.Linear(token_channels, grid_channels)
        self.grid_stem = nn.Conv2d(2 * grid_channels + 6, grid_channels, 3, padding=1)
        self.grid_blocks = nn.Sequential(*(GridBlock(grid_channels, tuple(d)) for d in dilations))
        self.pixel_query = nn.Conv2d(channels, query_channels, 1)
        self.grid_key = nn.Conv2d(grid_channels, query_channels, 1, bias=False)
        self.column_logit = nn.Conv2d(grid_channels, 1, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
        self.elevation_knots = nn.Parameter(torch.full((elevation_knots,), 3.))

    @staticmethod
    def cell_elevation(intrinsics, image_height, h, bin_depth):
        """Camera-frame vertical coordinate y = (v - cy) / fy * z_k (m) of every (row, bin) cell, (B, h, K)."""
        k = intrinsics.float()
        vs = (torch.arange(h, device=k.device, dtype=torch.float32) + 0.5) * image_height / h - 0.5
        return (vs[None, :, None] - k[:, 1, 2, None, None]) / k[:, 1, 1, None, None] * bin_depth.float()[None, None, :]

    def elevation_visibility(self, y):
        """Learned piecewise-linear visibility weight over the camera-frame vertical coordinate y (m)."""
        lo, hi = self.elevation_range
        n = self.elevation_knots.numel()
        t = (y.clamp(lo, hi) - lo) * ((n - 1) / (hi - lo))
        i0 = t.floor().clamp(0, n - 2)
        f = t - i0
        i0 = i0.long()[..., None]
        knots = self.elevation_knots.float()
        slots = torch.arange(n, device=y.device)
        hat = (i0 == slots) * (1.0 - f)[..., None] + (i0 + 1 == slots) * f[..., None]
        return (hat * knots).sum(-1).sigmoid()

    def organize_returns(self, radar, image_width, w, normalize):
        """Bilinearly splat return embeddings into the (K, w) grid -> features (B, C, K, w), counts (B, K, w)."""
        tokens, valid, u, z = radar
        b, n = u.shape
        k = self.bins
        x = ((u.float() + 0.5) * w / image_width - 0.5).clamp(-2.0, w + 1.0)
        kappa = ((normalize(z.float()) + 1.0) * 0.5 * k - 0.5).clamp(-2.0, k + 1.0)
        x0, k0 = x.floor(), kappa.floor()
        fx, fk = x - x0, kappa - k0
        x0, k0 = x0.long(), k0.long()
        values = torch.where(valid[..., None], self.return_embed(tokens.float()), 0.0)
        kk = torch.cat([k0, k0, k0 + 1, k0 + 1], 1)
        xx = torch.cat([x0, x0 + 1, x0, x0 + 1], 1)
        wk, wx = 1.0 - fk, 1.0 - fx
        weight = torch.cat([wk * wx, wk * fx, fk * wx, fk * fx], 1)
        weight = weight * (valid.repeat(1, 4) & (kk >= 0) & (kk < k) & (xx >= 0) & (xx < w))
        index = kk.clamp(0, k - 1) * w + xx.clamp(0, w - 1)
        counts = values.new_zeros(b, k * w).scatter_add(1, index, weight)
        features = values.new_zeros(b, k * w, self.grid_channels).scatter_add(
            1, index[..., None].expand(-1, -1, self.grid_channels), weight[..., None] * values.repeat(1, 4, 1))
        return features.reshape(b, k, w, self.grid_channels).permute(0, 3, 1, 2), counts.reshape(b, k, w)

    def forward(self, features, belief, radar, image_hw, intrinsics, depth_belief):
        """features (B, C, h, w), belief logits (B, K, h, w) -> verified belief logits (B, K, h, w)."""
        b, _, h, w = features.shape
        H, W = image_hw
        k, cg = self.bins, self.grid_channels
        with torch.autocast(features.device.type, enabled=False):
            x = features.float()
            p = belief.float().softmax(1)
            surface = self.surface(x).sigmoid()
            bin_depth = depth_belief.bin_depths(x.device)
            visibility = self.elevation_visibility(self.cell_elevation(intrinsics, H, h, bin_depth))
            mass = (surface * visibility.permute(0, 2, 1)[..., None]) * p
            occupancy = mass.sum(2)
            f = self.lift(x)
            lifted = torch.bmm(mass.permute(0, 3, 1, 2).reshape(b * w, k, h),
                               f.permute(0, 3, 2, 1).reshape(b * w, h, cg))
            lifted = lifted.reshape(b, w, k, cg).permute(0, 3, 2, 1) / (occupancy[:, None] + 1e-3)
            returns, counts = self.organize_returns(radar, W, w, depth_belief.normalize)
            centres = (torch.arange(k, device=x.device, dtype=torch.float32) + .5) * (2. / k) - 1.
            kin = intrinsics.float()
            fx, cx = kin[:, 0, 0, None], kin[:, 0, 2, None]
            us = (torch.arange(w, device=x.device, dtype=torch.float32) + .5) * W / w - .5
            azimuth = torch.atan((us[None] - cx) / fx)
            cell = (W / w / fx).log()
            grid = torch.cat([lifted, returns, occupancy.log1p()[:, None], counts.log1p()[:, None],
                              (counts - occupancy)[:, None],
                              centres[None, None, :, None].expand(b, 1, k, w),
                              azimuth[:, None, None, :].expand(b, 1, k, w),
                              cell[:, :, None, None].expand(b, 1, k, w)], 1)
            g = self.grid_blocks(conv2d_contiguous(self.grid_stem, grid))
            column = self.column_logit(g)[:, 0, :, None, :]
            q = self.pixel_query(x).permute(0, 3, 2, 1).reshape(b * w, h, self.query_channels)
            keys = self.grid_key(g).permute(0, 3, 1, 2).reshape(b * w, self.query_channels, k)
            delta = torch.bmm(q, keys).reshape(b, w, h, k).permute(0, 3, 2, 1) / math.sqrt(self.query_channels) + column
            return (p + 1e-6).log() + self.gate * delta
