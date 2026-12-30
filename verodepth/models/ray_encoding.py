"""Calibrated camera-ray encoding at feature-cell centres."""
import math
import torch
from torch import nn


@torch.no_grad()
def camera_ray_features(intrinsics, image_hw, feature_hw, periods, reference_focal, dtype=torch.float32):
    """Normalised ray directions (x, y) and their Fourier features, (B, 2 + 4 * len(periods), h, w).

    x = (u - cx) / fx, y = (v - cy) / fy, with (u, v) the full-resolution pixel coordinate of each cell centre.
    The frequencies are expressed in pixels of a camera with focal length `reference_focal`.
    """
    h, w = image_hw
    hh, ww = feature_hw
    k = intrinsics.float()
    fx = k[:, 0, 0, None, None, None]
    fy = k[:, 1, 1, None, None, None]
    cx = k[:, 0, 2, None, None, None]
    cy = k[:, 1, 2, None, None, None]
    u = (torch.arange(ww, device=k.device, dtype=torch.float32) + 0.5) * w / ww - 0.5
    v = (torch.arange(hh, device=k.device, dtype=torch.float32) + 0.5) * h / hh - 0.5
    x = (u[None, None, None, :] - cx) / fx
    y = (v[None, None, :, None] - cy) / fy
    p = k.new_tensor(periods)[None, :, None, None]
    ax = 2 * math.pi * reference_focal * x / p
    ay = 2 * math.pi * reference_focal * y / p
    expand = lambda a: a.to(dtype).expand(-1, -1, hh, ww)
    return torch.cat([expand(x), expand(y), expand(ax.sin()), expand(ax.cos()),
                      expand(ay.sin()), expand(ay.cos())], 1)


class CameraRays:
    """Per-forward cache of ray features, keyed by feature resolution and compute dtype."""

    def __init__(self, intrinsics, image_hw, periods, reference_focal):
        self.intrinsics, self.image_hw = intrinsics, image_hw
        self.periods, self.reference_focal = periods, reference_focal
        self.cache = {}

    def __call__(self, x):
        device = x.device.type
        dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else x.dtype
        key = (tuple(x.shape[-2:]), dtype)
        if key not in self.cache:
            self.cache[key] = camera_ray_features(self.intrinsics, self.image_hw, x.shape[-2:],
                                                  self.periods, self.reference_focal, dtype)
        return self.cache[key]


class RayInjection(nn.Conv2d):
    """Adds a learned 1x1 projection of the camera-ray encoding to a feature map (zero-initialised)."""

    def __init__(self, ray_channels, channels):
        super().__init__(ray_channels, channels, 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, rays):
        return x + super().forward(rays(x)).to(x.dtype)
