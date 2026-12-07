


import torch
from typing import List, Dict, Sequence

from ._base import EncoderMixin
from ._senet import (
    SENet,
    SEBottleneck,
    SEResNetBottleneck,
    SEResNeXtBottleneck,
)


class SENetEncoder(SENet, EncoderMixin):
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


        self.layer0_pool = self.layer0.pool
        self.layer0.pool = torch.nn.Identity()

        del self.last_linear
        del self.avg_pool

    def get_stages(self) -> Dict[int, Sequence[torch.nn.Module]]:
        return {
            16: [self.layer3],
            32: [self.layer4],
        }

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = [x]

        if self._depth >= 1:
            x = self.layer0(x)
            features.append(x)

        if self._depth >= 2:
            x = self.layer0_pool(x)
            x = self.layer1(x)
            features.append(x)

        if self._depth >= 3:
            x = self.layer2(x)
            features.append(x)

        if self._depth >= 4:
            x = self.layer3(x)
            features.append(x)

        if self._depth >= 5:
            x = self.layer4(x)
            features.append(x)

        return features

    def load_state_dict(self, state_dict, **kwargs):
        state_dict.pop("last_linear.bias", None)
        state_dict.pop("last_linear.weight", None)
        super().load_state_dict(state_dict, **kwargs)


senet_encoders = {
    "senet154": {
        "encoder": SENetEncoder,
        "pretrained_settings": {
            "imagenet": {
                "repo_id": "smp-hub/senet154.imagenet",
                "revision": "249f45efc9881ba560a0c480128edbc34ab87e40",
            }
        },
        "params": {
            "out_channels": [3, 128, 256, 512, 1024, 2048],
            "block": SEBottleneck,
            "dropout_p": 0.2,
            "groups": 64,
            "layers": [3, 8, 36, 3],
            "num_classes": 1000,
            "reduction": 16,
        },
    },
    "se_resnet50": {
        "encoder": SENetEncoder,
        "pretrained_settings": {
            "imagenet": {
                "repo_id": "smp-hub/se_resnet50.imagenet",
                "revision": "e6b4bc2dc85226c3d3474544410724a485455459",
            }
        },
        "params": {
            "out_channels": [3, 64, 256, 512, 1024, 2048],
            "block": SEResNetBottleneck,
            "layers": [3, 4, 6, 3],
            "downsample_kernel_size": 1,
            "downsample_padding": 0,
            "dropout_p": None,
            "groups": 1,
            "inplanes": 64,
            "input_3x3": False,
            "num_classes": 1000,
            "reduction": 16,
        },
    },
    "se_resnet101": {
        "encoder": SENetEncoder,
        "pretrained_settings": {
            "imagenet": {
                "repo_id": "smp-hub/se_resnet101.imagenet",
                "revision": "71fe95cc0a27f444cf83671f354de02dc741b18b",
            }
        },
        "params": {
            "out_channels": [3, 64, 256, 512, 1024, 2048],
            "block": SEResNetBottleneck,
            "layers": [3, 4, 23, 3],
            "downsample_kernel_size": 1,
            "downsample_padding": 0,
            "dropout_p": None,
            "groups": 1,
            "inplanes": 64,
            "input_3x3": False,
            "num_classes": 1000,
            "reduction": 16,
        },
    },
    "se_resnet152": {
        "encoder": SENetEncoder,
        "pretrained_settings": {
            "imagenet": {
                "repo_id": "smp-hub/se_resnet152.imagenet",
                "revision": "e79fc3d9d76f197bd76a2593c2054edf1083fe32",
            }
        },
        "params": {
            "out_channels": [3, 64, 256, 512, 1024, 2048],
            "block": SEResNetBottleneck,
            "layers": [3, 8, 36, 3],
            "downsample_kernel_size": 1,
            "downsample_padding": 0,
            "dropout_p": None,
            "groups": 1,
            "inplanes": 64,
            "input_3x3": False,
            "num_classes": 1000,
            "reduction": 16,
        },
    },
    "se_resnext50_32x4d": {
        "encoder": SENetEncoder,
        "pretrained_settings": {
            "imagenet": {
                "repo_id": "smp-hub/se_resnext50_32x4d.imagenet",
                "revision": "73246406d879a2b0e3fdfe6fddd56347d38f38ae",
            }
        },
        "params": {
            "out_channels": [3, 64, 256, 512, 1024, 2048],
            "block": SEResNeXtBottleneck,
            "layers": [3, 4, 6, 3],
            "downsample_kernel_size": 1,
            "downsample_padding": 0,
            "dropout_p": None,
            "groups": 32,
            "inplanes": 64,
            "input_3x3": False,
            "num_classes": 1000,
            "reduction": 16,
        },
    },
    "se_resnext101_32x4d": {
        "encoder": SENetEncoder,
        "pretrained_settings": {
            "imagenet": {
                "repo_id": "smp-hub/se_resnext101_32x4d.imagenet",
                "revision": "18808a4276f46421d358a9de554e0b93c2795df4",
            }
        },
        "params": {
            "out_channels": [3, 64, 256, 512, 1024, 2048],
            "block": SEResNeXtBottleneck,
            "layers": [3, 4, 23, 3],
            "downsample_kernel_size": 1,
            "downsample_padding": 0,
            "dropout_p": None,
            "groups": 32,
            "inplanes": 64,
            "input_3x3": False,
            "num_classes": 1000,
            "reduction": 16,
        },
    },
}
