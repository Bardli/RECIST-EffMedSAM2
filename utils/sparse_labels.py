"""Read-only integer label planes. No saved plane views the original array."""
import operator
import numpy as np


class SparseLabelPlanes:
    def __init__(self, source, occupied):
        self.shape = source.shape
        self.ndim = 3
        self.dtype = source.dtype
        self.zero = np.zeros(source.shape[1:], dtype=source.dtype)
        self.zero.setflags(write=False)
        self.planes = {}
        for z in occupied:
            plane = np.array(source[z], order="C", copy=True)
            plane.setflags(write=False)
            self.planes[z] = plane

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        return (self[z] for z in range(len(self)))

    def __getitem__(self, z):
        i = operator.index(z)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(z)
        return self.planes.get(i, self.zero)


def compact_labels(source):
    if source is None or source.ndim != 3 or source.dtype.kind not in "iub":
        return source
    occupied = []
    for z, plane in enumerate(source):
        if plane.any():
            occupied.append(z)
            if len(occupied) * 2 > len(source):
                return source  # dense fallback; do not duplicate a dense volume
    return SparseLabelPlanes(source, occupied)
