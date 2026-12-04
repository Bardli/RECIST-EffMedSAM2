"""Reproduce site-split EAY131 uint8 windows from the original Final HU input."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .ct_inputs import abdomen_image, raw_hu
from .windows import WINDOWS

# Final names encode the export bucket, *not* the primary diagnosis.
_FINAL = re.compile(r"EAY131-\d+_acq\d+_\d+(?:\.\d+)*_seg\d+__([a-z_]+)(?:__roi\d+_cc\d+)?\.npz")
_SOFT = frozenset("""
abdomen_nos adrenal biliary bladder bowel breast chest_nos chest_wall extremity gyn_organ
kidney liver lymph_node mediastinum other pancreas pelvis_nos peritoneum pleura prostate
retroperitoneum soft_tissue spleen stomach_esoph vascular
""".split())


def has_final_name(path: Path) -> bool:
    return _FINAL.fullmatch(path.name) is not None


@dataclass
class EayHU:
    imgs: np.ndarray
    site: str
    level: int
    width: int

    def window(self, planes: Sequence[int] | None = None) -> np.ndarray:
        # Historical exporter: float32 clip -> scale -> truncate to uint8.
        # The SAM input loader then divides those bytes by 255 (not a continuous HU window).
        z = range(len(self.imgs)) if planes is None else planes
        out = np.empty((len(z), *self.imgs.shape[1:]), dtype=np.float32)
        lo = self.level - self.width / 2
        hi = self.level + self.width / 2
        for i, source_z in enumerate(z):
            x = self.imgs[source_z].astype(np.float32)
            np.clip(x, lo, hi, out=x)
            x -= lo
            x /= self.width
            x *= 255
            out[i] = x.astype(np.uint8)
            out[i] /= 255
        return out

    def metadata(self) -> dict:
        return {"window_policy": "eay_final_site_uint8_v1", "window_site": self.site,
                "window_level_hu": self.level, "window_width_hu": self.width}


def primary_sam_ct(data, path: Path, require_raw: bool = False) -> EayHU | np.ndarray:
    """Route only identifiable EAY Final HU. Never infer units or site from extrema."""
    match = _FINAL.fullmatch(path.name)
    keys = data.files if hasattr(data, "files") else data.keys()
    if not match or "intensity_encoding" in keys or require_raw:
        return abdomen_image(data, require_raw=require_raw)
    image = np.asarray(data["imgs"])
    hu = _final_hu(image, keys, match.group(1))
    return hu if hu is not None else abdomen_image({"imgs": image})


def native_nn_ct(data, path: Path) -> np.ndarray:
    """Quickstart: no SAM window or normalized-input fallback for nnInteractive."""
    keys = data.files if hasattr(data, "files") else data.keys()
    if "intensity_encoding" in keys:
        return raw_hu(data)
    match = _FINAL.fullmatch(path.name)
    if match:
        hu = _final_hu(np.asarray(data["imgs"]), keys, match.group(1))
        if hu is not None:
            return hu.imgs
    raise ValueError("nnInteractive needs native HU: use a tagged CT or its original EAY Final HU NPZ. "
                     "A pre-windowed SAM image cannot restore HU.")


def _final_hu(image, keys, site: str) -> EayHU | None:
    is_int16 = image.dtype.kind == "i" and image.dtype.itemsize == 2
    is_float64 = image.dtype.kind == "f" and image.dtype.itemsize == 8
    if not (is_int16 or is_float64):
        # Includes pre-windowed EAY uint8 twins: normalize, never re-window.
        return None
    if "hu_slope" in keys or "hu_intercept" in keys:
        raise ValueError("Ambiguous EAY CT: scaling fields without intensity_encoding")
    if (image.ndim != 3 or not image.size or
            not all(k in keys for k in ("spacing", "recist", "origin", "direction"))):
        raise ValueError("Not the EAY Final HU layout; use the original Final NPZ or --window-dir")
    if is_float64:
        # Only one Final source uses scaled floating HU. Range can disprove a
        # normalized-image interpretation; it cannot select an anatomical site.
        lo, hi = float(image.min()), float(image.max())
        if not np.isfinite([lo, hi]).all():
            raise ValueError("Non-finite EAY CT")
        if 0 <= lo <= hi <= 255:
            raise ValueError("Ambiguous EAY float64 intensities; supply its verified --window-dir")
    if site == "lung":
        width, level = WINDOWS["lung"]
    elif site == "bone":
        width, level = WINDOWS["bone"]
    elif site in _SOFT:
        width, level = WINDOWS["soft_tissue"]
    else:
        raise ValueError(f"Unknown EAY Final site {site!r}; provide its verified --window-dir")
    return EayHU(image, site, level, width)
