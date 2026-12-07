
from __future__ import absolute_import, division, print_function, unicode_literals
import torch


def pairwise_iou_rotated(boxes1, boxes2):
    pass


    return torch.ops.detectron2.box_iou_rotated(boxes1, boxes2)
