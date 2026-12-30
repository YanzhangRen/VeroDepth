"""Depth belief: a categorical distribution over log-spaced camera-Z bins, carried across decoder scales."""
import math
import torch
from torch import nn

from .layers import resize


class DepthBelief(nn.Module):
    """Belief logits have shape (B, K, h, w); bin k covers an equal interval of normalised log depth in [-1, 1]."""

    def __init__(self, init_channels, stage_channels, bins=128, min_depth=0.5, max_depth=120.0):
        super().__init__()
        self.bins = bins
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)
        self.log_min = math.log(min_depth)
        self.span = math.log(max_depth / min_depth)
        self.init = nn.Conv2d(init_channels, bins, 1)
        nn.init.zeros_(self.init.bias)
        self.correction = nn.ModuleDict({s: nn.Conv2d(c, bins, 1) for s, c in stage_channels.items()})
        self.feedback = nn.ModuleDict({s: nn.Conv2d(bins, c, 1) for s, c in stage_channels.items()})
        for layer in (*self.correction.values(), *self.feedback.values()):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def normalize(self, depth):
        """Metric depth (m) -> normalised log depth in [-1, 1]."""
        return 2 * (depth.clamp(self.min_depth, self.max_depth).log() - self.log_min) / self.span - 1

    def to_depth(self, z):
        """Normalised log depth -> metric depth (m), clamped to the depth range."""
        log = (z + 1) * (.5 * self.span) + self.log_min
        return log.clamp(self.log_min, self.log_min + self.span).exp()

    def bin_centres(self, device):
        return (torch.arange(self.bins, device=device, dtype=torch.float32) + 0.5) * (2.0 / self.bins) - 1.0

    def bin_depths(self, device):
        """Metric camera-Z of every bin centre, (K,)."""
        return ((self.bin_centres(device) + 1.0) * (0.5 * self.span) + self.log_min).exp()

    def initial(self, features):
        with torch.autocast(features.device.type, enabled=False):
            return self.init(features.float())

    def propagate(self, belief, features, stage):
        """Interpolate bin probabilities to the new scale and add a learned logit correction."""
        with torch.autocast(features.device.type, enabled=False):
            p = resize(belief.softmax(1), features.shape[-2:])
            return (p + 1e-6).log() + self.correction[stage](features.float())

    def feed_back(self, features, belief, stage):
        """Project the (verified) belief back into the decoder features."""
        with torch.autocast(features.device.type, enabled=False):
            f = self.feedback[stage](belief.softmax(1))
        return features + f.to(features.dtype)

    def expectation(self, belief):
        """Expected normalised log depth, (B, 1, h, w)."""
        with torch.autocast(belief.device.type, enabled=False):
            centres = self.bin_centres(belief.device)
            return (belief.softmax(1) * centres[:, None, None]).sum(1, keepdim=True)
