"""ZJU-4DRadarCam, read from the released data folder (image/, radar_png/, gt/, {train,val,test}.txt)."""
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset

from .common import make_sample, raster_points, read_depth_png, read_rgb, read_split_file

# Intrinsics of the 1280x720 released images (published by the dataset authors).
INTRINSICS = ((643.67089874925102, 0., 631.34981290491908),
              (0., 643.54259444006982, 367.31040913213513),
              (0., 0., 1.))
IMAGE_HW = (720, 1280)


class ZJU4DRadarCam(Dataset):
    """Rows `crop_rows` of every frame; radar = projected 4D radar depth PNG; GT = single-scan LiDAR depth PNG."""

    def __init__(self, root, split='test', crop_rows=(240, 540), max_points=512):
        self.root = Path(root).expanduser()
        self.split = split
        self.crop_rows = tuple(crop_rows)
        self.max_points = max_points
        self.ids = read_split_file(self.root / f'{split}.txt')
        k = np.array(INTRINSICS, dtype=np.float32)
        k[1, 2] -= self.crop_rows[0]
        self.intrinsics = k

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        frame = self.ids[index]
        y0, y1 = self.crop_rows
        image = read_rgb(self.root / 'image' / f'{frame}.png')
        radar = read_depth_png(self.root / 'radar_png' / f'{frame}.png')
        depth = read_depth_png(self.root / 'gt' / f'{frame}.png')
        if image.shape[:2] != IMAGE_HW or radar.shape != IMAGE_HW or depth.shape != IMAGE_HW:
            raise ValueError(f'Unexpected ZJU-4DRadarCam frame size: {frame}')
        radar = radar[y0:y1]
        points, mask = raster_points(radar, self.max_points)
        return make_sample(image[y0:y1], points, mask, self.intrinsics, depth[y0:y1], frame)
