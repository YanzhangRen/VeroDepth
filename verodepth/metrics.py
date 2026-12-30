"""Depth metrics: per-frame means over valid ground-truth pixels, averaged over frames.

MAE / RMSE in mm, iMAE / iRMSE in 1/km, AbsRel and delta1 (< 1.25) unitless. For a cap c, pixels with
0 < GT <= c are evaluated and predictions are clamped to [min_depth, c]; frames without valid pixels are skipped.
"""
import torch

METRICS = ('mae', 'rmse', 'imae', 'irmse', 'absrel', 'delta1')


def frame_metrics(pred, gt, cap, min_depth=0.5):
    """pred, gt (B, 1, H, W) in metres -> ({metric: (B,)}, valid pixel count (B,))."""
    p = pred.float().nan_to_num(nan=min_depth, posinf=cap, neginf=min_depth).clamp(min_depth, cap).flatten(1)
    g = gt.float().flatten(1)
    valid = (g > 0) & (g <= cap)
    n = valid.sum(1)
    mask = valid.float()
    safe_g = g.clamp_min(1e-6)
    diff = p - g
    inv_diff = p.reciprocal() - safe_g.reciprocal()

    def mean(x):
        return (x * mask).sum(1) / n.clamp_min(1)

    return dict(mae=mean(diff.abs()) * 1000, rmse=mean(diff.square()).sqrt() * 1000,
                imae=mean(inv_diff.abs()) * 1000, irmse=mean(inv_diff.square()).sqrt() * 1000,
                absrel=mean(diff.abs() / safe_g),
                delta1=mean((torch.maximum(p / safe_g, safe_g / p) < 1.25).float())), n


class DepthMetrics:
    def __init__(self, caps=(50, 70, 80), min_depth=0.5):
        self.caps, self.min_depth = tuple(caps), min_depth
        self.sums = {c: dict.fromkeys(METRICS, 0.) for c in self.caps}
        self.frames = dict.fromkeys(self.caps, 0)
        self.per_frame = []

    @torch.no_grad()
    def update(self, pred, gt, frame_ids=None):
        rows = [dict(frame_id=f) for f in (frame_ids or [None] * gt.shape[0])]
        for cap in self.caps:
            values, n = frame_metrics(pred, gt, cap, self.min_depth)
            keep = n > 0
            for k, v in values.items():
                self.sums[cap][k] += v[keep].double().sum().item()
                for row, x, ok in zip(rows, v.tolist(), keep.tolist()):
                    row[f'{k}@{cap}'] = x if ok else None
            self.frames[cap] += int(keep.sum())
        self.per_frame += rows

    def compute(self):
        return {c: dict({k: v / max(self.frames[c], 1) for k, v in self.sums[c].items()}, frames=self.frames[c])
                for c in self.caps}
