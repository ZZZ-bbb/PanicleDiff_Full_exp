from mmseg.models.backbones import ResNetV1c
from mmseg.registry import MODELS


@MODELS.register_module()
class DummyResNet(ResNetV1c):
    pass


    def __init__(self, **kwargs) -> None:
        print('Hello world!')
        super().__init__(**kwargs)
