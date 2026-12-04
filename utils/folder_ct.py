"""Apply an explicit SAM window to the primary NPZ, independent of path and filename."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ct_inputs import abdomen_image, stored_hu_input, window_hu_planes
from .eay_window import EayHU
from .windows import WINDOWS


@dataclass
class FolderHU:
    imgs: np.ndarray
    name: str
    # None: untagged native HU. Match the EAY exporter's byte quantization.
    scale: tuple[float, float] | None

    def window(self, planes=None):
        width, level = WINDOWS[self.name]
        if self.scale is None:
            return EayHU(self.imgs, self.name, level, width).window(planes)
        zs = list(range(len(self.imgs))) if planes is None else planes
        return window_hu_planes((self.imgs, *self.scale), zs, width=width, level=level)

    def metadata(self):
        width, level = WINDOWS[self.name]
        return dict(window_policy="folder_preset", window_name=self.name,
                    window_width_hu=width, window_level_hu=level,
                    window_scaling="eay_uint8" if self.scale is None else "continuous_float32")


def folder_sam_ct(data, name: str) -> FolderHU | np.ndarray:
    keys = data.files if hasattr(data, "files") else data.keys()
    tagged = "intensity_encoding" in keys
    if not tagged and ("hu_slope" in keys or "hu_intercept" in keys):
        raise ValueError("Ambiguous scaling: hu_slope/hu_intercept require intensity_encoding.")
    if name == "windowed":
        if tagged:
            raise ValueError("Tagged HU is not pre-windowed. Select a raw HU window.")
        # Validates range and normalizes; no HU clip or second window.
        image = np.asarray(data["imgs"])
        if image.dtype != np.uint8 and image.dtype.kind != "f":
            raise ValueError("For windowed mode use a uint8 or normalized floating SAM image. "
                             "For native HU, choose soft_tissue, lung or bone instead.")
        return abdomen_image({"imgs": image})
    if name not in WINDOWS:
        raise ValueError(f"Unknown window: {name}")
    if tagged:
        imgs, slope, intercept = stored_hu_input(data)
        if not imgs.size:
            raise ValueError("Empty CT")
        return FolderHU(imgs, name, (slope, intercept))
    imgs = np.asarray(data["imgs"])
    if imgs.ndim != 3 or not imgs.size:
        raise ValueError("Expected a non-empty (Z,Y,X) CT")
    if imgs.dtype == np.uint8:
        raise ValueError("Found uint8 instead of native HU. Use --window windowed.")
    # Original EAY Final uses int16, with a float64 variant. Never infer site
    # from range. Ambiguous floats require an explicit representation.
    if imgs.dtype.kind == "f":
        lo, hi = float(imgs.min()), float(imgs.max())
        if not np.isfinite([lo, hi]).all():
            raise ValueError("Non-finite CT intensities")
        if 0 <= lo <= hi <= 255:
            raise ValueError("Ambiguous float image: use --window windowed for a SAM image, "
                             "or supply tagged HU for a native CT.")
    elif not (imgs.dtype.kind == "i" and imgs.dtype.itemsize == 2):
        raise ValueError("Untagged HU must be int16 or floating point; otherwise supply tagged HU.")
    return FolderHU(imgs, name, None)
