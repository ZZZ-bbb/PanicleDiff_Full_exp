import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from model import read_split


def read_mask(path):
    with Image.open(path) as image:
        data = np.asarray(image)
    if data.ndim == 3 and data.shape[2] in (3, 4):
        if not np.array_equal(data[:, :, 0], data[:, :, 1]) or not np.array_equal(data[:, :, 0], data[:, :, 2]):
            raise ValueError(f'Mask channels differ: {path}')
        if data.shape[2] == 4 and np.any(data[:, :, 3] != 255):
            raise ValueError(f'Nonopaque mask: {path}')
        data = data[:, :, 0]
    if data.ndim != 2 or data.dtype != np.uint8 or not np.isin(data, [0, 255]).all():
        raise ValueError(f'Invalid binary mask: {path}')
    return data > 0


def scores(tp, fp, fn, tn):
    def divide(a, b):
        return a / b if b else 0.0
    return {'precision': divide(tp, tp + fp), 'recall': divide(tp, tp + fn),
            'f1': divide(2 * tp, 2 * tp + fp + fn), 'iou': divide(tp, tp + fp + fn)}


def evaluate(predictions, masks, names):
    rows = []
    for name in names:
        mask_name = Path(name).stem + '.png'
        pp, gp = predictions / mask_name, masks / mask_name
        if pp.resolve() == gp.resolve():
            raise ValueError('Prediction and ground truth refer to the same file')
        pred, gt = read_mask(pp), read_mask(gp)
        if pred.shape != gt.shape:
            raise ValueError(f'Mask dimensions differ: {name}')
        counts = {'tp': int(np.count_nonzero(pred & gt)), 'fp': int(np.count_nonzero(pred & ~gt)),
                  'fn': int(np.count_nonzero(~pred & gt)), 'tn': int(np.count_nonzero(~pred & ~gt))}
        rows.append({'image_name': name, **counts, **scores(**counts)})
    totals = {key: sum(row[key] for row in rows) for key in ['tp', 'fp', 'fn', 'tn']}
    summary = {'n': len(rows),
               'mean_per_image': {key: float(np.mean([row[key] for row in rows])) for key in ['precision', 'recall', 'f1', 'iou']},
               'pooled_pixels': scores(**totals), 'counts': totals}
    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--masks', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path(__file__).resolve().parents[1] / '01_Dataset/cvrp_test.txt')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    rows, summary = evaluate(args.predictions, args.masks, read_split(args.split))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'per_image_metrics.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
