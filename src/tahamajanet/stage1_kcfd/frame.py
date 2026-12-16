"""Put images and boxes in the pixel frame the model actually sees.

The Qwen2.5-VL processor resizes every image so both sides are multiples of 28
and the area stays inside [min_pixels, max_pixels]. Box targets written in the
pre-resize frame are then off by a factor the model cannot observe. We do the
resize ourselves, before the processor, and move the boxes with it.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from PIL import Image

FACTOR = 28                        # patch size 14 x merge size 2
DEFAULT_MIN_PIXELS = 56 * 56
DEFAULT_MAX_PIXELS = 1280 * 28 * 28


def model_frame_size(width: int, height: int, *, min_pixels: int | None = None,
                     max_pixels: int | None = None, factor: int = FACTOR) -> Tuple[int, int]:
    """(width, height) after the processor's resize; same rule as Qwen's smart_resize."""
    low = DEFAULT_MIN_PIXELS if min_pixels is None else int(min_pixels)
    high = DEFAULT_MAX_PIXELS if max_pixels is None else int(max_pixels)
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > high:
        beta = math.sqrt(height * width / high)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < low:
        beta = math.sqrt(low / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return w, h


def to_model_frame(image: Image.Image, *, min_pixels: int | None = None,
                   max_pixels: int | None = None) -> Tuple[Image.Image, Tuple[float, float]]:
    """Return the resized image and the (sx, sy) that maps old boxes to the new frame."""
    size = model_frame_size(*image.size, min_pixels=min_pixels, max_pixels=max_pixels)
    scale = (size[0] / image.size[0], size[1] / image.size[1])
    if size != image.size:
        image = image.resize(size, Image.Resampling.BICUBIC)
    return image, scale


def scale_box(box: Sequence[float], scale: Tuple[float, float]) -> List[float]:
    sx, sy = scale
    return [float(box[0]) * sx, float(box[1]) * sy, float(box[2]) * sx, float(box[3]) * sy]
