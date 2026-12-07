

import random
import torch

from .densepose_base import DensePoseBaseSampler


class DensePoseUniformSampler(DensePoseBaseSampler):
    pass


    def __init__(self, count_per_class: int = 8):
        pass


        super().__init__(count_per_class)

    def _produce_index_sample(self, values: torch.Tensor, count: int):
        pass


        k = values.shape[1]
        return random.sample(range(k), count)
