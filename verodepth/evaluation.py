"""Model loading and dataset evaluation."""
import torch
from torch.utils.data import DataLoader

from .datasets import build_dataset
from .metrics import DepthMetrics
from .models import build_model


def load_model(model_cfg, weights, device='cpu'):
    """Build the model described by `model_cfg` ({name, params}) and load released weights."""
    model = build_model(model_cfg['name'], **model_cfg.get('params', {}))
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    if checkpoint.get('model') != model_cfg['name']:
        raise ValueError(f"{weights} holds {checkpoint.get('model')!r} weights, "
                         f"the config expects {model_cfg['name']!r}")
    if tuple(checkpoint['depth_range']) != model.depth_range:
        raise ValueError(f"depth range {checkpoint['depth_range']} of {weights} "
                         f"differs from the config {model.depth_range}")
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(), checkpoint


def to_device(batch, device):
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
    if device.type == 'cuda':
        out['image'] = out['image'].contiguous(memory_format=torch.channels_last)
    return out


@torch.no_grad()
def predict(model, batch, precision='bf16'):
    """batch: dict from a VeroDepth dataset (already on the model's device) -> depth (B, 1, H, W) in metres."""
    device = batch['image'].device.type
    with torch.autocast(device, dtype=torch.bfloat16, enabled=precision == 'bf16' and device == 'cuda'):
        return model(batch['image'], batch['points'], batch['point_mask'], batch['intrinsics'])


@torch.no_grad()
def evaluate(model, loader, device, caps=(50, 70, 80), min_depth=0.5, precision='bf16', log_every=100):
    metrics = DepthMetrics(caps, min_depth)
    for i, cpu_batch in enumerate(loader):
        batch = to_device(cpu_batch, device)
        depth = predict(model, batch, precision)
        if not torch.isfinite(depth).all():
            raise FloatingPointError('non-finite prediction')
        metrics.update(depth, batch['depth'], list(cpu_batch['frame_id']))
        if log_every and (i + 1) % log_every == 0:
            print(f'  {i + 1}/{len(loader)} batches', flush=True)
    return metrics


def make_loader(dataset_cfg, batch_size, num_workers):
    params = {k: v for k, v in dataset_cfg.items() if k != 'name'}
    dataset = build_dataset(dataset_cfg['name'], **params)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=False)
