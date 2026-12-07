from itertools import zip_longest
from math import fsum
from numbers import Integral

import numpy as np


METRIC_NAMES = ('IoU', 'F1', 'Precision', 'Recall')


def _binary_mask(mask):
    array = np.asarray(mask)
    if array.ndim != 2 or array.size == 0:
        raise ValueError('Each mask must be a nonempty two-dimensional array')
    if array.dtype.kind not in 'buif' or not np.isin(array, [0, 1, 255]).all():
        raise ValueError('Binary masks must contain only 0, 1, or 255')
    return array > 0


def confusion_counts(ground_truth, prediction):
    ground_truth = _binary_mask(ground_truth)
    prediction = _binary_mask(prediction)
    if ground_truth.shape != prediction.shape:
        raise ValueError('Ground truth and prediction dimensions must match')
    return {
        'tp': int(np.count_nonzero(prediction & ground_truth)),
        'fp': int(np.count_nonzero(prediction & ~ground_truth)),
        'fn': int(np.count_nonzero(~prediction & ground_truth)),
        'tn': int(np.count_nonzero(~prediction & ~ground_truth)),
    }


def metrics_from_counts(tp, fp, fn, tn=0):
    if any(not isinstance(value, Integral) or value < 0 for value in (tp, fp, fn, tn)):
        raise ValueError('Confusion counts must be nonnegative integers')
    tp, fp, fn = int(tp), int(fp), int(fn)

    def divide(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    return {
        'IoU': divide(tp, tp + fp + fn),
        'F1': divide(2 * tp, 2 * tp + fp + fn),
        'Precision': divide(tp, tp + fp),
        'Recall': divide(tp, tp + fn),
    }


def per_image_metrics(ground_truth, prediction):
    return metrics_from_counts(**confusion_counts(ground_truth, prediction))


def iou_score(ground_truth, prediction):
    return per_image_metrics(ground_truth, prediction)['IoU']


def f1_score(ground_truth, prediction):
    return per_image_metrics(ground_truth, prediction)['F1']


def precision_score(ground_truth, prediction):
    return per_image_metrics(ground_truth, prediction)['Precision']


def recall_score(ground_truth, prediction):
    return per_image_metrics(ground_truth, prediction)['Recall']


def mean_per_image_metrics(ground_truth_masks, prediction_masks):
    missing = object()
    rows = []
    for ground_truth, prediction in zip_longest(ground_truth_masks, prediction_masks, fillvalue=missing):
        if ground_truth is missing or prediction is missing:
            raise ValueError('Ground truth and prediction image counts must match')
        rows.append(per_image_metrics(ground_truth, prediction))
    if not rows:
        raise ValueError('At least one image pair is required')
    return {
        'n': len(rows),
        'per_image': rows,
        'mean_per_image': {
            name: fsum(row[name] for row in rows) / len(rows)
            for name in METRIC_NAMES
        },
    }
