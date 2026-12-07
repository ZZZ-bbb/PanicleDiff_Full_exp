# -*- coding: utf-8 -*-

from dataclasses import dataclass
from typing import Optional


@dataclass
class ShapeSpec:
    pass


    channels: Optional[int] = None
    height: Optional[int] = None
    width: Optional[int] = None
    stride: Optional[int] = None
