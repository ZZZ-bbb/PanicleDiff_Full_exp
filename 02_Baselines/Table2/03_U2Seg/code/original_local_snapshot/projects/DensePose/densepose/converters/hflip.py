

from typing import Any

from .base import BaseConverter


class HFlipConverter(BaseConverter):
    pass


    registry = {}
    dst_type = None

    @classmethod


    def convert(cls, predictor_outputs: Any, transform_data: Any, *args, **kwargs):
        pass


        return super(HFlipConverter, cls).convert(
            predictor_outputs, transform_data, *args, **kwargs
        )
