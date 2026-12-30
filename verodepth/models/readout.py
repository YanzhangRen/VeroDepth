"""Readouts from the 1/4-scale depth belief to a full-resolution depth map."""
import torch
from torch import nn
import torch.nn.functional as F

from .layers import ConvNormAct, resize
from .ray_encoding import RayInjection


class ConvHead(nn.Module):
    """3x3 conv, activation, 1x1 conv; the output layer is zero-initialised (optionally run in FP32)."""

    def __init__(self, in_channels, hidden_channels, out_channels, activation=nn.ReLU, fp32_output=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, hidden_channels, 3, padding=1)
        self.act = activation()
        self.out = nn.Conv2d(hidden_channels, out_channels, 1)
        self.fp32_output = fp32_output
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = self.act(self.conv(x))
        if not self.fp32_output:
            return self.out(h)
        with torch.autocast(h.device.type, enabled=False):
            return self.out(h.float())


class FullResolutionReadout(nn.Module):
    """Upsampled belief expectation plus a full-resolution log-depth residual predicted from features and RGB."""

    def __init__(self, in_channels=64, channels=48, hidden_channels=32, ray_channels=34):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, channels, 1)
        self.proj_ray = RayInjection(ray_channels, channels)
        self.fuse = nn.Sequential(ConvNormAct(channels + 3, channels), ConvNormAct(channels, channels))
        self.fuse_ray = RayInjection(ray_channels, channels)
        self.residual = ConvHead(channels, hidden_channels, 1)
        self.residual_ray = RayInjection(ray_channels, 1)

    def forward(self, features, image, expectation, image_hw, rays):
        """features (B, C, H/2, W/2), normalised RGB (B, 3, H, W), expectation (B, 1, H/4, W/4) -> (B, 1, H, W)."""
        f = self.proj_ray(resize(self.proj(features), image_hw), rays)
        f = self.fuse_ray(self.fuse(torch.cat([f, image.to(f.dtype)], 1)), rays)
        return resize(expectation, image_hw) + self.residual_ray(self.residual(f), rays).float()


def bilinear_mask_bias(factor, floor=1e-3):
    """Mask logits that make convex upsampling equal to bilinear interpolation (up to `floor`), (9 * r * r,)."""
    def weights_1d(s):
        t = (s + .5) / factor - .5
        w = {-1: 0., 0: 1. - abs(t), 1: 0.}
        w[1 if t > 0 else -1] = abs(t)
        return w
    bias = torch.empty(9, factor, factor, dtype=torch.float64)
    for sy in range(factor):
        for sx in range(factor):
            wy, wx = weights_1d(sy), weights_1d(sx)
            for ky in range(3):
                for kx in range(3):
                    bias[ky * 3 + kx, sy, sx] = (1 - floor) * wy[ky - 1] * wx[kx - 1] + floor / 9
    return bias.log().flatten().float()


def convex_upsample(z, mask_logits, factor):
    """z (B, 1, h, w), mask_logits (B, 9 * r * r, h, w) -> (B, 1, h * r, w * r).

    Each output pixel is a softmax-weighted (convex) combination of the 3x3 neighbourhood of its source cell.
    """
    b, _, h, w = z.shape
    m = mask_logits.reshape(b, 1, 9, factor, factor, h, w).softmax(2)
    nb = F.unfold(F.pad(z, (1, 1, 1, 1), mode='replicate'), 3).reshape(b, 1, 9, 1, 1, h, w)
    return (m * nb).sum(2).permute(0, 1, 4, 2, 5, 3).reshape(b, 1, h * factor, w * factor)


class ConvexUpsamplingReadout(nn.Module):
    """Belief expectation plus a 1/4-scale residual, upsampled by learned convex combination weights."""

    def __init__(self, in_channels=128, residual_hidden=64, mask_hidden=128, factor=4):
        super().__init__()
        self.factor = factor
        self.residual = ConvHead(in_channels, residual_hidden, 1, nn.SiLU, fp32_output=True)
        self.mask = ConvHead(in_channels, mask_hidden, 9 * factor * factor, nn.SiLU, fp32_output=True)
        with torch.no_grad():
            self.mask.out.bias.copy_(bilinear_mask_bias(factor))

    def forward(self, features, expectation, image_hw):
        """features (B, C, h, w), expectation (B, 1, h, w) -> (B, 1, H, W)."""
        z = expectation + self.residual(features)
        with torch.autocast(features.device.type, enabled=False):
            mask = self.mask(features.float())
            out = convex_upsample(z.float(), mask.float(), self.factor)
        return out[..., :image_hw[0], :image_hw[1]]
