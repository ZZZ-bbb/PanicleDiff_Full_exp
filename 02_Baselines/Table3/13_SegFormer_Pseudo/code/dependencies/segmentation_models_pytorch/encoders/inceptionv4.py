


import torch
import torch.nn as nn

from typing import List

from ._base import EncoderMixin
from ._inceptionv4 import InceptionV4


class InceptionV4Encoder(InceptionV4, EncoderMixin):
    def __init__(
        self,
        out_channels: List[int],
        depth: int = 5,
        output_stride: int = 32,
        **kwargs,
    ):
        if depth > 5 or depth < 1:
            raise ValueError(
                f"{self.__class__.__name__} depth should be in range [1, 5], got {depth}"
            )
        super().__init__(**kwargs)

        self._depth = depth
        self._in_channels = 3
        self._out_channels = out_channels
        self._output_stride = output_stride
        self._out_indexes = [2, 4, 8, 14, len(self.features) - 1]


        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.kernel_size == (3, 3):
                    m.padding = (1, 1)
            if isinstance(m, nn.MaxPool2d):
                m.padding = (1, 1)


        del self.last_linear

    def make_dilated(self, *args, **kwargs):
        raise ValueError(
            "InceptionV4 encoder does not support dilated mode "
            "due to pooling operation for downsampling!"
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        depth = 0
        features = [x]

        for i, module in enumerate(self.features):
            x = module(x)

            if i in self._out_indexes:
                features.append(x)
                depth += 1


            if not torch.jit.is_scripting() and depth > self._depth:
                break

        features = features[: self._depth + 1]
        return features

    def load_state_dict(self, state_dict, **kwargs):
        state_dict.pop("last_linear.bias", None)
        state_dict.pop("last_linear.weight", None)
        super().load_state_dict(state_dict, **kwargs)


inceptionv4_encoders = {
    "inceptionv4": {
        "encoder": InceptionV4Encoder,
        "pretrained_settings": {
            "imagenet": {
                "repo_id": "smp-hub/inceptionv4.imagenet",
                "revision": "918fb54f07811d82a4ecde3a51156041d0facba9",
            },
            "imagenet+background": {
                "repo_id": "smp-hub/inceptionv4.imagenet-background",
                "revision": "8c2a48e20d2709ee64f8421c61be309f05bfa536",
            },
        },
        "params": {
            "out_channels": [3, 64, 192, 384, 1024, 1536],
            "num_classes": 1001,
        },
    }
}
