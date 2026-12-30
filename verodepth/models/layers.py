"""Convolutional and attention building blocks."""
import torch
from torch import nn
import torch.nn.functional as F


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def conv2d_contiguous(layer, x):
    """Apply a Conv2d with contiguous weights, independent of the module's memory format."""
    return F.conv2d(x, layer.weight.contiguous(), layer.bias,
                    layer.stride, layer.padding, layer.dilation, layer.groups)


class ConvNormAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.norm = nn.GroupNorm(8, out_channels)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        nn.init.zeros_(self.norm2.weight)

    def forward(self, x):
        return F.silu(x + self.norm2(self.conv2(self.conv1(x))))


class AxialAttention(nn.Module):
    """Self-attention along image columns, then along rows, each with a zero-initialised residual gate."""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.norm_col = nn.GroupNorm(8, channels)
        self.attn_col = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.norm_row = nn.GroupNorm(8, channels)
        self.attn_row = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.gate_col = nn.Parameter(torch.zeros(1))
        self.gate_row = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm_col(x).permute(0, 3, 2, 1).reshape(b * w, h, c)
        y = self.attn_col(y, y, y, need_weights=False)[0].reshape(b, w, h, c).permute(0, 3, 2, 1)
        x = x + self.gate_col.to(y.dtype) * y
        y = self.norm_row(x).permute(0, 2, 3, 1).reshape(b * h, w, c)
        y = self.attn_row(y, y, y, need_weights=False)[0].reshape(b, h, w, c).permute(0, 3, 1, 2)
        return x + self.gate_row.to(y.dtype) * y
