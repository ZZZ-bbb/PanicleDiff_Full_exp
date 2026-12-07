
from abc import ABCMeta, abstractmethod
from typing import Dict
import torch.nn as nn

from detectron2.layers import ShapeSpec

__all__ = ["Backbone"]


class Backbone(nn.Module, metaclass=ABCMeta):
    pass


    def __init__(self):
        pass


        super().__init__()

    @abstractmethod
    def forward(self):
        pass


        pass

    @property
    def size_divisibility(self) -> int:
        pass


        return 0

    @property
    def padding_constraints(self) -> Dict[str, int]:
        pass


        return {}

    def output_shape(self):
        pass


        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name], stride=self._out_feature_strides[name]
            )
            for name in self._out_features
        }
