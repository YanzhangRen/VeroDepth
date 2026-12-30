"""nuScenes CAM_FRONT with the single-scan RADAR_FRONT and single-sweep LIDAR_TOP projections.

The radar point lists, the LiDAR depth maps and the frame index are produced once by `scripts/prepare_nuscenes.py`
under `depth_root`; RGB images are read from the original nuScenes `root`.
"""
import json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset

from .common import make_sample, nearest_raster, raster_points, read_depth_png, read_rgb


class NuScenes(Dataset):
    """Full 900x1600 CAM_FRONT frames; radar returns beyond `max_radar_depth` are clipped to it."""

    def __init__(self, root, depth_root, split='val', max_points=512, max_radar_depth=120.0):
        self.root = Path(root).expanduser()
        self.depth_root = Path(depth_root).expanduser()
        self.split = split
        self.max_points = max_points
        self.max_radar_depth = max_radar_depth
        index = self.depth_root / f'{split}.json'
        if not index.is_file():
            raise FileNotFoundError(f'{index} not found; run scripts/prepare_nuscenes.py first')
        self.frames = json.loads(index.read_text())['frames']
        self.ids = [Path(f['image']).stem for f in self.frames]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        image = read_rgb(self.root / frame['image'])
        h, w = image.shape[:2]
        returns = np.load(self.depth_root / frame['radar']).astype(np.float32)
        u, v, z = np.round(returns[:, 0]).astype(np.int32), np.round(returns[:, 1]).astype(np.int32), returns[:, 2]
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z > 0)
        radar = nearest_raster(u[inside], v[inside], z[inside], (h, w))
        radar = np.clip(radar, 0, self.max_radar_depth)
        points, mask = raster_points(radar, self.max_points)
        depth = read_depth_png(self.depth_root / frame['depth'])
        return make_sample(image, points, mask, frame['intrinsics'], depth, self.ids[index])
