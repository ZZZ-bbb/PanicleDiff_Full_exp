

from detectron2.structures import BitMasks, Instances

from densepose.converters import ToMaskConverter


class MaskFromDensePoseSampler:
    pass


    def __call__(self, instances: Instances) -> BitMasks:
        pass


        return ToMaskConverter.convert(
            instances.pred_densepose, instances.pred_boxes, instances.image_size
        )
