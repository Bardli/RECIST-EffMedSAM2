"""Seed-anchored, per-lesion Z grids for EfficientMedSAM2 Tiny only."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite
from typing import Iterable, Iterator

import numpy as np


@dataclass(frozen=True)
class NativeSlab:
    lo: int
    seed: int
    hi: int

    def __post_init__(self) -> None:
        if not (0 <= self.lo <= self.seed <= self.hi):
            raise ValueError("Invalid slab or seed")

    @property
    def mid(self) -> int:
        return self.seed - self.lo

    @property
    def last(self) -> int:
        return self.hi - self.lo

    def locations(self) -> tuple[float, ...]:
        return tuple(range(self.lo, self.hi + 1))


@dataclass(frozen=True)
class ZSlab(NativeSlab):
    dz: float
    target: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (0 < self.dz < self.target and isfinite(self.target)):
            raise ValueError("ZSlab requires positive native spacing below the target")

    @property
    def mid(self) -> int:
        return ceil((self.seed - self.lo) * self.dz / self.target)

    @property
    def last(self) -> int:
        return self.mid + ceil((self.hi - self.seed) * self.dz / self.target)

    def locations(self) -> tuple[float, ...]:
        # The virtual grid stays uniform. Only its source intensities are
        # border-replicated where a partial final interval would exceed the crop.
        return tuple(max(self.lo, min(self.hi, self.seed + k * self.target / self.dz))
                     for k in range(-self.mid, self.last - self.mid + 1))

    def restore(self, scores: Iterable[tuple[int, np.ndarray]], *,
                reverse: bool) -> Iterator[tuple[int, np.ndarray]]:
        """Yield original absolute Z and binary mask. Keep only adjacent logits."""
        direction = -1 if reverse else 1
        bound = self.lo if reverse else self.hi
        expected = self.mid
        z = self.seed
        previous = None
        for fi, current in scores:
            if fi != expected or not 0 <= fi <= self.last:
                raise ValueError("Unexpected prediction frame order")
            if previous is None:
                yield z, current > 0
                z += direction
            else:
                interval = abs(fi - self.mid)
                while direction * (bound - z) >= 0:
                    position = abs(z - self.seed) * self.dz / self.target
                    if position > interval:
                        break
                    alpha = position - (interval - 1)
                    value = current if alpha == 1 else (1 - alpha) * previous + alpha * current
                    yield z, value > 0
                    z += direction
            previous = current
            expected += direction
        # Pinned backend skips reverse tracking when the seed is frame zero.
        if not (reverse and self.mid == 0 and previous is None):
            if expected != (0 if reverse else self.last) + direction or z != bound + direction:
                raise ValueError("Incomplete Z propagation")


class ZBatch:
    """Pack unique, possibly fractional source planes for one CT invocation."""
    def __init__(self, slabs: dict[int, NativeSlab]):
        self.slabs = slabs
        coords = {lab: slab.locations() for lab, slab in slabs.items()}
        self.positions = sorted({p for points in coords.values() for p in points})
        index = {p: i for i, p in enumerate(self.positions)}
        self.indices = {lab: tuple(index[p] for p in points) for lab, points in coords.items()}
        self.needed = sorted({z for p in self.positions for z in (floor(p), ceil(p))})

    def sample(self, planes: np.ndarray, lookup: dict[int, int] | None) -> np.ndarray:
        """Interpolate windowed, single-channel images before RGB expansion."""
        out = np.empty((len(self.positions), *planes.shape[1:]), dtype=np.float32)
        for i, pos in enumerate(self.positions):
            lo, hi = floor(pos), ceil(pos)
            a, b = (lo, hi) if lookup is None else (lookup[lo], lookup[hi])
            if a == b:
                out[i] = planes[a]
            else:
                out[i] = (hi - pos) * planes[a] + (pos - lo) * planes[b]
        return out

    def crop(self, images, label: int, frame_offset):
        ids = self.indices[label]
        if frame_offset is not None:
            # The cache keys must identify the actual image, not lo + frame_idx.
            frame_offset(ids)
        if ids[-1] - ids[0] + 1 == len(ids):
            return images[ids[0]:ids[-1]+1]
        return images[list(ids)]

    def metadata(self) -> dict:
        return {"packed_frames": len(self.positions),
                "slabs": {str(lab): {"bounds": [s.lo, s.hi], "seed_z": s.seed,
                                     "input_frames": s.hi - s.lo + 1,
                                     "model_frames": s.last + 1, "model_seed": s.mid}
                          for lab, s in self.slabs.items()}}


ADAPTIVE_TARGET_MM = 3.0
MIN_RECIST_MM = 20.0
MIN_MODEL_FRAMES = 10


def adaptive_batch(
    prompts: dict[int, tuple[int, int, int, float]], dz: float,
) -> tuple[ZBatch | None, dict]:
    """Plan each label independently, packing the union only if at least one changes."""
    if not isfinite(dz) or dz <= 0:
        raise ValueError("Invalid native Z spacing")
    slabs: dict[int, NativeSlab] = {}
    details = {}
    count = 0
    for lab, (lo, seed, hi, length_mm) in prompts.items():
        if not isfinite(length_mm) or length_mm < 0:
            raise ValueError("Invalid effective prompt length")
        original = NativeSlab(lo, seed, hi)
        candidate = ZSlab(lo, seed, hi, dz, ADAPTIVE_TARGET_MM) if dz < ADAPTIVE_TARGET_MM else None
        n = original.last + 1
        m = candidate.last + 1 if candidate is not None else n
        if candidate is None:
            reason = "native_spacing"
        elif length_mm < MIN_RECIST_MM:
            reason = "short_prompt"
        elif m < MIN_MODEL_FRAMES:
            reason = "too_few_frames"
        elif m >= n:
            reason = "no_frame_reduction"
        else:
            reason = "resampled"
        applied = reason == "resampled"
        chosen = candidate if applied else original
        slabs[lab] = chosen
        count += int(applied)
        details[str(lab)] = dict(
            bounds=[lo, hi], seed_z=seed, effective_recist_mm=length_mm,
            input_frames=n, candidate_frames=m, model_frames=chosen.last + 1,
            model_seed=chosen.mid, model_spacing_mm=ADAPTIVE_TARGET_MM if applied else dz,
            applied=applied, reason=reason,
        )
    batch = ZBatch(slabs) if count else None
    info = dict(policy="adaptive_recist_v1", native_mm=dz, target_mm=ADAPTIVE_TARGET_MM,
                min_recist_mm=MIN_RECIST_MM, min_model_frames=MIN_MODEL_FRAMES,
                applied=bool(count), mixed=0 < count < len(slabs), slabs=details)
    if batch is not None:
        info["packed_frames"] = len(batch.positions)
    return batch, info


def write_propagation(writer, label: int, frames, z_lo: int,
                      batch: ZBatch | None, *, reverse: bool) -> None:
    slab = None if batch is None else batch.slabs[label]
    if not isinstance(slab, ZSlab):
        for fi, _, lg in frames:
            writer.write_slice(label, z_lo + int(fi), (lg[0] > 0.0).cpu().numpy()[0])
        return
    scores = ((int(fi), lg[0, 0].float().cpu().numpy()) for fi, _, lg in frames)
    for z, mask in slab.restore(scores, reverse=reverse):
        writer.write_slice(label, z, mask)
