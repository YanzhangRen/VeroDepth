"""View-of-Delft, projected on the fly from the released KITTI-format files.

Frames come from lidar/ImageSets/{train,val,test}.txt (train/val read the training/ folders, test reads testing/).
Radar returns and LiDAR points are projected with the per-frame calibration P2 @ R0_rect @ Tr_velo_to_cam;
depth is rectified camera-Z. Ground truth is the current LiDAR scan (nearest return per pixel).
"""
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .common import make_sample, nearest_raster, point_list, read_split_file

IMAGE_WH = (1936, 1216)
SPLIT_FOLDERS = {'train': 'training', 'val': 'training', 'test': 'testing'}


def read_cloud(path, width):
    cloud = np.fromfile(path, dtype='<f4')
    if cloud.size % width:
        raise ValueError(f'Point cloud has a partial record: {path}')
    cloud = cloud.reshape(-1, width)
    if not np.isfinite(cloud).all():
        raise ValueError(f'Non-finite point cloud: {path}')
    return cloud


def read_calibration(path):
    """P2 (3x4) and the sensor-to-rectified-camera transform R0_rect @ Tr_velo_to_cam (3x4)."""
    fields = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
    projection = np.array(fields['P2'].split(), dtype=np.float32).reshape(3, 4)
    rect = np.array(fields['R0_rect'].split(), dtype=np.float32).reshape(3, 3)
    extrinsic = np.array(fields['Tr_velo_to_cam'].split(), dtype=np.float32).reshape(3, 4)
    if not np.array_equal(projection[:, 3], [0, 0, 0]):
        raise ValueError(f'Unsupported calibration (P2 with translation): {path}')
    return projection, rect @ extrinsic


def project(cloud, projection, sensor_to_camera, crop):
    """Integer crop-relative pixel (u, v) and camera-Z (m) of the points in front of the camera inside the crop."""
    camera = cloud[:, :3] @ sensor_to_camera[:, :3].T + sensor_to_camera[:, 3]
    front = np.flatnonzero(camera[:, 2] > 0)
    uvw = camera[front] @ projection[:, :3].T + projection[:, 3]
    u, v = np.rint(uvw[:, :2] / uvw[:, 2:3]).T
    left, top, right, bottom = crop
    inside = (u >= left) & (u < right) & (v >= top) & (v < bottom)
    return u[inside].astype(np.intp) - left, v[inside].astype(np.intp) - top, camera[front[inside], 2]


class ViewOfDelft(Dataset):
    """`crop` = (left, top, right, bottom) in native pixels; radar = single 4D radar scan (radar/ folder)."""

    def __init__(self, root, split='test', crop=(0, 608, 1936, 1216), max_points=512):
        self.root = Path(root).expanduser()
        if split not in SPLIT_FOLDERS:
            raise ValueError(f'split must be one of {sorted(SPLIT_FOLDERS)}')
        self.split = split
        self.crop = tuple(crop)
        self.max_points = max_points
        self.ids = read_split_file(self.root / 'lidar' / 'ImageSets' / f'{split}.txt')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        frame = self.ids[index]
        folder = SPLIT_FOLDERS[self.split]
        lidar_dir = self.root / 'lidar' / folder
        radar_dir = self.root / 'radar' / folder
        left, top, right, bottom = self.crop
        with Image.open(lidar_dir / 'image_2' / f'{frame}.jpg') as source:
            if source.size != IMAGE_WH:
                raise ValueError(f'Unexpected View-of-Delft image size: {frame}')
            image = np.array(source.convert('RGB'))[top:bottom, left:right]
        shape = image.shape[:2]
        p_lidar, t_lidar = read_calibration(lidar_dir / 'calib' / f'{frame}.txt')
        p_radar, t_radar = read_calibration(radar_dir / 'calib' / f'{frame}.txt')
        if not np.array_equal(p_lidar, p_radar):
            raise ValueError(f'Radar and LiDAR camera intrinsics differ: {frame}')
        depth = nearest_raster(*project(read_cloud(lidar_dir / 'velodyne' / f'{frame}.bin', 4),
                                        p_lidar, t_lidar, self.crop), shape)
        u, v, z = project(read_cloud(radar_dir / 'velodyne' / f'{frame}.bin', 7), p_radar, t_radar, self.crop)
        order = np.lexsort((z, u, v))
        points, mask = point_list(u[order], v[order], z[order], self.max_points)
        k = p_lidar[:, :3].copy()
        k[0, 2] -= left
        k[1, 2] -= top
        return make_sample(image, points, mask, k, depth, frame)
