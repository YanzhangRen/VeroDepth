"""Build the nuScenes radar/LiDAR projections and frame index read by `verodepth.datasets.NuScenes`.

For every keyframe of the official validation scenes except the last one of each scene, writes
    <out>/<split>/radar/<frame>.npy   single RADAR_FRONT scan projected into CAM_FRONT, (u, v, camera-Z) float32
    <out>/<split>/lidar/<frame>.png   single LIDAR_TOP sweep projected into CAM_FRONT, uint16 depth * 256
    <out>/<split>.json                frame index with relative paths and CAM_FRONT intrinsics
Radar: all devkit radar filters disabled, rounded pixels at least one pixel inside the image, depth > 1 m,
one return per pixel (the last one written). LiDAR: 1 m < depth < 256 m, floored pixels, nearest return per pixel.

Requires `pip install nuscenes-devkit`.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud, RadarPointCloud
from nuscenes.utils.geometry_utils import view_points
from nuscenes.utils.splits import create_splits_scenes

MAX_LIDAR_DEPTH = 255.996
NUSC = None


def to_camera(cloud, sensor_data, camera_data):
    """Sensor frame -> global (at the sensor timestamp) -> CAM_FRONT frame (at the camera timestamp), in place."""
    sensor = NUSC.get('calibrated_sensor', sensor_data['calibrated_sensor_token'])
    sensor_pose = NUSC.get('ego_pose', sensor_data['ego_pose_token'])
    camera = NUSC.get('calibrated_sensor', camera_data['calibrated_sensor_token'])
    camera_pose = NUSC.get('ego_pose', camera_data['ego_pose_token'])
    cloud.rotate(Quaternion(sensor['rotation']).rotation_matrix)
    cloud.translate(np.asarray(sensor['translation']))
    cloud.rotate(Quaternion(sensor_pose['rotation']).rotation_matrix)
    cloud.translate(np.asarray(sensor_pose['translation']))
    cloud.translate(-np.asarray(camera_pose['translation']))
    cloud.rotate(Quaternion(camera_pose['rotation']).rotation_matrix.T)
    cloud.translate(-np.asarray(camera['translation']))
    cloud.rotate(Quaternion(camera['rotation']).rotation_matrix.T)
    return np.asarray(camera['camera_intrinsic'])


def project_radar(sample):
    radar = NUSC.get('sample_data', sample['data']['RADAR_FRONT'])
    camera = NUSC.get('sample_data', sample['data']['CAM_FRONT'])
    cloud = RadarPointCloud.from_file(os.path.join(NUSC.dataroot, radar['filename']))
    intrinsics = to_camera(cloud, radar, camera)
    depth = cloud.points[2]
    pixels = view_points(cloud.points[:3], intrinsics, normalize=True)
    keep = ((depth > 1) & (pixels[0] > 1) & (pixels[0] < camera['width'] - 1)
            & (pixels[1] > 1) & (pixels[1] < camera['height'] - 1))
    xy = np.round(pixels[:2, keep]).astype(np.int32)
    raster = np.zeros((camera['height'], camera['width']), dtype=np.float32)
    for (x, y), d in zip(xy.T, depth[keep]):
        raster[y, x] = d
    y, x = np.nonzero(raster)
    return np.column_stack((x, y, raster[y, x])).astype(np.float32)


def project_lidar(sample):
    lidar = NUSC.get('sample_data', sample['data']['LIDAR_TOP'])
    camera = NUSC.get('sample_data', sample['data']['CAM_FRONT'])
    cloud = LidarPointCloud.from_file(os.path.join(NUSC.dataroot, lidar['filename']))
    intrinsics = to_camera(cloud, lidar, camera)
    height, width = camera['height'], camera['width']
    depth = np.full((height, width), np.inf, dtype=np.float32)
    z = cloud.points[2, :].astype(np.float32)
    front = (z > 1.0) & (z < MAX_LIDAR_DEPTH)
    if np.any(front):
        pixels = view_points(cloud.points[:3, front], intrinsics, normalize=True)
        u, v, z = pixels[0], pixels[1], z[front]
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        np.minimum.at(depth, (v[inside].astype(np.int32), u[inside].astype(np.int32)), z[inside])
    depth[np.isinf(depth)] = 0.0
    return np.clip(depth * 256.0, 0, 65535).astype(np.uint16)


def frames(split):
    scenes = set(create_splits_scenes()[split])
    for scene in NUSC.scene:
        if scene['name'] not in scenes:
            continue
        token = scene['first_sample_token']
        while token != scene['last_sample_token']:
            sample = NUSC.get('sample', token)
            yield scene['name'], sample
            token = sample['next']


def process(task):
    token, out, split = task
    sample = NUSC.get('sample', token)
    camera = NUSC.get('sample_data', sample['data']['CAM_FRONT'])
    stem = Path(camera['filename']).stem
    radar_path = out / split / 'radar' / f'{stem}.npy'
    lidar_path = out / split / 'lidar' / f'{stem}.png'
    np.save(radar_path, project_radar(sample))
    Image.fromarray(project_lidar(sample)).save(lidar_path, format='PNG')
    intrinsics = NUSC.get('calibrated_sensor', camera['calibrated_sensor_token'])['camera_intrinsic']
    return dict(token=token, image=camera['filename'], radar=str(radar_path.relative_to(out)),
                depth=str(lidar_path.relative_to(out)), intrinsics=intrinsics)


def main():
    global NUSC
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataroot', required=True, help='nuScenes root (samples/, sweeps/, v1.0-trainval/)')
    parser.add_argument('--out', required=True, help='output directory (NUSCENES_DEPTH_ROOT)')
    parser.add_argument('--splits', nargs='+', default=['val'], choices=['val'])
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out).expanduser().resolve()
    NUSC = NuScenes(version='v1.0-trainval', dataroot=args.dataroot, verbose=False)
    RadarPointCloud.disable_filters()
    for split in args.splits:
        for sub in ('radar', 'lidar'):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        tasks = [(sample['token'], out, split) for _, sample in frames(split)]
        with mp.get_context('fork').Pool(args.workers) as pool:
            records = pool.map(process, tasks, chunksize=16)
        (out / f'{split}.json').write_text(json.dumps(dict(split=split, frames=records)) + '\n')
        print(f'{split}: {len(records)} frames -> {out / split}', flush=True)


if __name__ == '__main__':
    main()
