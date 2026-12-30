"""Evaluate released VeroDepth / VeroDepth-Lite weights on a dataset split.

Example:
    python scripts/evaluate.py --config configs/verodepth_nuscenes.yaml
    python scripts/evaluate.py --config configs/verodepth_lite_vod.yaml --root /data/view_of_delft_PUBLIC
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verodepth.config import load_config, resolve  # noqa: E402
from verodepth.evaluation import evaluate, load_model, make_loader  # noqa: E402
from verodepth.metrics import METRICS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--weights', help='released .pth file (default: eval.weights in the config, relative to the repo)')
    ap.add_argument('--root', help='dataset root (overrides dataset.root)')
    ap.add_argument('--depth-root', help='nuScenes: output directory of scripts/prepare_nuscenes.py')
    ap.add_argument('--split')
    ap.add_argument('--batch-size', type=int)
    ap.add_argument('--num-workers', type=int)
    ap.add_argument('--precision', choices=('bf16', 'fp32'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--output', type=Path, help='write the summary as JSON')
    ap.add_argument('--per-frame', type=Path, help='write per-frame metrics as CSV')
    a = ap.parse_args()

    cfg = load_config(a.config)
    data, ev = cfg['dataset'], cfg['eval']
    for key, value in (('root', a.root), ('depth_root', a.depth_root), ('split', a.split)):
        if value is not None:
            data[key] = value
    for key, value in (('batch_size', a.batch_size), ('num_workers', a.num_workers), ('precision', a.precision)):
        if value is not None:
            ev[key] = value
    data = resolve(data, 'dataset')
    weights = Path(a.weights or ev['weights'])
    if not weights.is_absolute() and not weights.exists():
        weights = ROOT / weights

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    model, _ = load_model(cfg['model'], weights, device)
    if device.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
    loader = make_loader(data, ev['batch_size'], ev['num_workers'])
    print(f"{cfg['model']['name']} | {data['name']} {data['split']}: {len(loader.dataset)} frames | {weights.name}",
          flush=True)

    start = time.time()
    metrics = evaluate(model, loader, device, ev['caps'], cfg['model'].get('params', {}).get('min_depth', 0.5),
                       ev['precision'])
    summary = metrics.compute()
    print(f'{time.time() - start:.0f} s')
    print('cap   frames ' + ' '.join(f'{m:>9}' for m in METRICS))
    for cap, row in summary.items():
        print(f'{cap:>3} m {row["frames"]:>7} ' + ' '.join(f'{row[m]:9.3f}' for m in METRICS))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(model=cfg['model']['name'], dataset=data['name'], split=data['split'],
                                            weights=weights.name, precision=ev['precision'],
                                            results={str(c): r for c, r in summary.items()}), indent=2) + '\n')
    if a.per_frame:
        a.per_frame.parent.mkdir(parents=True, exist_ok=True)
        with open(a.per_frame, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics.per_frame[0]))
            writer.writeheader()
            writer.writerows(metrics.per_frame)


if __name__ == '__main__':
    main()
