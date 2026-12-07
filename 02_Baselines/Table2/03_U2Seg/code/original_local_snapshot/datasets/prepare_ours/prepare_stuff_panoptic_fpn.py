#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import functools
import json
import multiprocessing as mp
import numpy as np
import os
import time
from fvcore.common.download import download
from panopticapi.utils import rgb2id
from PIL import Image
import argparse


def _process_panoptic_to_semantic(input_panoptic, output_semantic, segments, id_map):
    panoptic = np.asarray(Image.open(input_panoptic), dtype=np.uint32)
    panoptic = rgb2id(panoptic)
    output = np.zeros_like(panoptic, dtype=np.uint8) + 255
    for seg in segments:
        cat_id = seg["category_id"]
        new_cat_id = id_map[cat_id]
        output[panoptic == seg["id"]] = new_cat_id
    Image.fromarray(output).save(output_semantic)


def separate_coco_semantic_from_panoptic(panoptic_json, panoptic_root, sem_seg_root, categories):
    pass


    os.makedirs(sem_seg_root, exist_ok=True)

    stuff_ids = [k["id"] for k in categories if k["isthing"] == 0]
    thing_ids = [k["id"] for k in categories if k["isthing"] == 1]
    id_map = {}
    assert len(stuff_ids) <= 254
    for i, stuff_id in enumerate(stuff_ids):
        id_map[stuff_id] = i + 1
    for thing_id in thing_ids:
        id_map[thing_id] = 0
    id_map[0] = 255

    with open(panoptic_json) as f:
        obj = json.load(f)

    pool = mp.Pool(processes=max(mp.cpu_count() // 2, 4))

    def iter_annotations():
        for anno in obj["annotations"]:
            file_name = anno["file_name"]
            segments = anno["segments_info"]
            input = os.path.join(panoptic_root, file_name)
            output = os.path.join(sem_seg_root, file_name)
            yield input, output, segments

    print("Start writing to {} ...".format(sem_seg_root))
    start = time.time()
    pool.starmap(
        functools.partial(_process_panoptic_to_semantic, id_map=id_map),
        iter_annotations(),
        chunksize=100,
    )
    print("Finished. time: {:.2f}s".format(time.time() - start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script for processing data with cluster numbers.')
    parser.add_argument('--split', type=str, default='train', help='Dataset split to use (e.g., train, test).')
    parser.add_argument('--cluster_num', type=str, default='800', help='Cluster number to use.')
    args = parser.parse_args()

    split = args.split
    cluster_num = args.cluster_num

    print(f"Split: {split}, Cluster Number: {cluster_num}")
    raw_annotation = json.load(open('datasets/prepare_ours/u2seg_annotations/panoptic_annotations/coco{}_{}.json'.format(split, cluster_num)))
    COCO_CATEGORIES = raw_annotation['categories']
    dataset_dir = 'datasets/prepare_ours/u2seg_annotations/panoptic_annotations'


    separate_coco_semantic_from_panoptic('datasets/prepare_ours/u2seg_annotations/panoptic_annotations/coco{}_{}.json'.format(split, cluster_num),
                                         'datasets/prepare_ours/u2seg_annotations/panoptic_annotations/coco{}_{}'.format(split, cluster_num),
                                         'datasets/prepare_ours/u2seg_annotations/panoptic_annotations/panoptic_stuff_coco{}_{}'.format(split, cluster_num),
                                         COCO_CATEGORIES
                                         )


