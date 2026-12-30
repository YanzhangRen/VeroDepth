from .nuscenes import NuScenes
from .vod import ViewOfDelft
from .zju import ZJU4DRadarCam

DATASETS = {'nuscenes': NuScenes, 'zju': ZJU4DRadarCam, 'vod': ViewOfDelft}


def build_dataset(name, **params):
    if name not in DATASETS:
        raise ValueError(f'Unknown dataset {name!r}; expected one of {sorted(DATASETS)}')
    return DATASETS[name](**params)


__all__ = ['NuScenes', 'ViewOfDelft', 'ZJU4DRadarCam', 'build_dataset', 'DATASETS']
