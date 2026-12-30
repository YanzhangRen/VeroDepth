"""Shared helpers for radar-camera depth datasets.

Every dataset returns a dict with
    image       uint8   (3, H, W)   RGB
    points      float32 (N, 3)      radar returns (u, v, camera-Z in m) in image pixels, zero-padded to N
    point_mask  bool    (N,)        True for real returns
    intrinsics  float32 (3, 3)      pinhole intrinsics of the returned image
    depth       float32 (1, H, W)   ground-truth camera-Z in m, 0 = no measurement
    frame_id    str
"""
import numpy as np
import torch
from PIL import Image


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def read_depth_png(path):
    """uint16 PNG storing depth * 256 -> float32 metres (0 = invalid)."""
    with Image.open(path) as image:
        depth = np.array(image).astype(np.float32) / 256.
    depth[depth <= 0] = 0.
    return depth


def nearest_raster(u, v, z, shape):
    """Image raster keeping the nearest positive depth per pixel, zero elsewhere."""
    raster = np.full(shape, np.inf, dtype=np.float32)
    np.minimum.at(raster, (v, u), z)
    raster[np.isinf(raster)] = 0
    return raster


def point_list(u, v, z, max_points):
    """Ordered returns -> fixed-size (max_points, 3) array and mask; evenly subsampled if there are more."""
    count = len(u)
    keep = np.arange(count)
    if count > max_points:
        keep = np.linspace(0, count - 1, max_points, dtype=np.int64)
    points = np.zeros((max_points, 3), dtype=np.float32)
    points[:len(keep)] = np.column_stack((u[keep], v[keep], z[keep]))
    mask = np.zeros(max_points, dtype=bool)
    mask[:len(keep)] = True
    return points, mask


def raster_points(raster, max_points):
    """Nonzero pixels of a radar depth raster in row-major order."""
    v, u = np.nonzero(raster > 0)
    return point_list(u, v, raster[v, u], max_points)


def make_sample(image, points, mask, intrinsics, depth, frame_id):
    return dict(image=torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1),
                points=torch.from_numpy(points), point_mask=torch.from_numpy(mask),
                intrinsics=torch.from_numpy(np.asarray(intrinsics, dtype=np.float32)),
                depth=torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32))[None],
                frame_id=frame_id)


def read_split_file(path):
    ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'Empty split list or duplicate frame ids: {path}')
    return ids
