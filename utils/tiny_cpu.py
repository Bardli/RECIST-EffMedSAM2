"""CPU Tiny optimizations. Only encoder outputs (not propagation state) are shared within a CT."""
from contextlib import contextmanager
from collections import OrderedDict

import numpy as np

from .prompts import axial_diameter_mm, find_recist_slices
from .storage import IndependentPredictionWriter


@contextmanager
def frame_cache(predictor):
    """Use the pinned backend's own feature expansion; cache at most 12 absolute Z planes."""
    offset = 0
    saved = predictor._get_image_feature
    previous_override = vars(predictor).get("_get_image_feature")

    def set_offset(start):
        nonlocal offset
        offset = start

    # Compute from the current state on a miss; do not retain a slab, CT, or mask in the keys.
    features = OrderedDict()

    def get_feature(state, frame_idx, batch_size):
        if frame_idx not in state["cached_features"]:
            key = offset[frame_idx] if isinstance(offset, tuple) else offset + frame_idx
            image = state["images"][frame_idx].to(state["device"]).float().unsqueeze(0)
            if key not in features:
                if len(features) >= 12:
                    features.popitem(last=False)
                features[key] = predictor.forward_image(image)
            features.move_to_end(key)
            state["cached_features"] = {frame_idx: (image, features[key])}
        return saved(state, frame_idx, batch_size)

    predictor._get_image_feature = get_feature
    try:
        yield set_offset
    finally:
        features.clear()
        if previous_override is None:
            del predictor._get_image_feature
        else:
            predictor._get_image_feature = previous_override


class SparseChannel:
    """Binary [Z,Y,X] interface; absent planes share a read-only zero plane."""
    ndim = 3

    def __init__(self, shape, zero):
        self.shape = shape
        self.zero = zero
        self.planes = {}

    def __getitem__(self, z):
        return self.planes.get(z, self.zero)

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        return (self[z] for z in range(self.shape[0]))

    def flush(self):
        pass  # The parent streams in-memory planes as ordinary NPY.

    def union(self, z, mask):
        if z < 0 or z >= self.shape[0]:
            raise IndexError(z)
        if z not in self.planes:
            self.planes[z] = np.zeros_like(self.zero)
        self.planes[z][mask] = 1


class SparsePredictionWriter(IndependentPredictionWriter):
    """Preserve independent ID channels and the release NPZ/score schema."""
    clip_in_place = True

    def __init__(self, *args, verify_archive=False, seed_slices=None, **kwargs):
        self.verify_archive = verify_archive
        self.seed_slices = seed_slices
        super().__init__(*args, **kwargs)

    def _index_inputs(self, recist, gt):
        if self.seed_slices is None:
            self.seed_slices = find_recist_slices(recist)
        self.prompt_ids = set(self.seed_slices)
        self.gt_by_z = []
        ids = set()
        if gt is not None:
            for sl in gt:
                counts = {}
                if sl.any():
                    labels, n = np.unique(sl, return_counts=True)
                    counts = {int(k): int(v) for k, v in zip(labels, n) if k}
                ids.update(counts)
                self.gt_by_z.append(counts)
            if not self.prompt_ids <= ids:
                raise ValueError("RECIST contains label ID absent from GT")
        self.ids = sorted(ids if gt is not None else self.prompt_ids)

    def _open_channels(self, scratch):
        zero = np.zeros(self.shape[1:], dtype=np.uint8)
        zero.setflags(write=False)
        self.channels = {lab: SparseChannel(self.shape, zero) for lab in self.ids}

    def write_slice(self, label, z, mask_2d):
        self.mark_attempted(label)
        m = np.asarray(mask_2d, dtype=bool)
        if m.shape != self.shape[1:]:
            raise ValueError("Unexpected prediction plane shape")
        if m.any():
            self.channels[int(label)].union(int(z), m)

    def write_volume(self, label, mask_3d):
        self.mark_attempted(label)
        if mask_3d.shape != self.shape:
            raise ValueError("Unexpected prediction volume shape")
        for z, plane in enumerate(mask_3d):
            self.write_slice(label, z, plane)

    def _statistics(self):
        pred, gt, inter = (dict.fromkeys(self.ids, 0) for _ in range(3))
        pmax, gmax = (dict.fromkeys(self.ids, 0.0) for _ in range(2))
        xy = np.asarray(self.spacing, dtype=np.float64).ravel()[:2]
        valid_xy = len(xy) == 2 and np.isfinite(xy).all() and (xy > 0).all()
        active = {}
        for lab, channel in self.channels.items():
            for z in channel.planes:
                active.setdefault(z, []).append(lab)
        overlap = 0
        for z in range(self.shape[0]):
            present = self.gt_by_z[z] if self.gt is not None else {}
            occupants = active.get(z, ())
            occupancy = np.zeros(self.shape[1:], dtype=np.uint32) if len(occupants) > 1 else None
            for lab in occupants:
                mask = self.channels[lab][z] != 0
                n = int(mask.sum())
                if not n:
                    continue
                pred[lab] += n
                if occupancy is not None:
                    occupancy += mask
                if valid_xy:
                    pmax[lab] = max(pmax[lab], axial_diameter_mm(mask, *xy))
                if lab in present:
                    inter[lab] += int(np.count_nonzero(mask & (self.gt[z] == lab)))
            if occupancy is not None:
                overlap += int(np.count_nonzero(occupancy > 1))
            for lab, count in present.items():
                if lab not in gt:  # confirmed nodal subsets retain original IDs
                    continue
                gt[lab] += count
                if valid_xy:
                    gmax[lab] = max(gmax[lab], axial_diameter_mm(self.gt[z] == lab, *xy))

        def measure(lab):
            has_gt = self.gt is not None
            return (pmax[lab] if valid_xy else None, gmax[lab] if valid_xy and has_gt else None,
                    gt[lab] if has_gt else None, inter[lab] if has_gt else None)

        return pred, overlap, self.seed_slices, measure

    def _stream_channels(self, stream):
        if not getattr(self, "reuse_zero_bytes", False):
            return super()._stream_channels(stream)
        # segs.npy is uint8, C-order; an absent plane emits exactly H*W zero bytes.
        zero_bytes = bytes(self.shape[1] * self.shape[2])
        for lab in self.ids:
            occupied = self.channels[lab].planes
            for z in range(self.shape[0]):
                plane = occupied.get(z)
                stream.write(zero_bytes if plane is None else np.ascontiguousarray(plane).tobytes())

    def close(self):
        self.channels.clear()
