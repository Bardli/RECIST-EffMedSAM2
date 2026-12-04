"""I/O-only parity tests. Do not instantiate a model."""
import gc
import weakref
from contextlib import nullcontext
import zipfile
import numpy as np
import pytest
from utils.postprocess import finalize_and_save_predictions
from utils.tiny_cpu import SparsePredictionWriter
from utils.sparse_labels import compact_labels, SparseLabelPlanes
from utils.prompts import find_recist_slices


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16, np.int32, np.bool_])
def test_planes_ref_and_dtype(dtype):
    a = np.zeros((8, 3, 7), dtype=dtype)
    a[4,1,2] = 1
    ref = weakref.ref(a)
    s = compact_labels(a)
    assert isinstance(s, SparseLabelPlanes)
    assert s.dtype == a.dtype
    np.testing.assert_array_equal(np.stack(list(s)), a)
    assert s[0] is s[-1] and not s[0].flags.writeable
    assert not np.shares_memory(s[4],a)
    del a
    gc.collect()
    assert ref() is None
    with pytest.raises(IndexError):
        s[8]


def test_dense_missing_and_empty():
    a = np.ones((5,3,2),np.uint16)
    assert compact_labels(a) is a
    assert compact_labels(None) is None
    assert compact_labels(np.zeros_like(a)).planes == {}


class Phases:
    def phase(self, name): return nullcontext()
    def lesion_postprocess(self, lab): return nullcontext()


@pytest.mark.parametrize('mode',['moving_centroid','exempt','nodal125'])
def test_channel_bytes_and_receipt(tmp_path, mode):
    r = np.zeros((20,16,20), dtype=np.uint16)
    g = np.zeros_like(r)
    r[0,2,1:6] = 3; r[0,10,2:9] = 512; r[17,6,2:9] = 66
    g[0:2,1:4,1:7] = 3; g[0:3,8:13,1:9] = 512; g[17,5:7,1:10] = 66
    g[14,9,9] = 1024  # unprompted, original ID retained
    runs = []
    for use in [False, True]:
        rr, gg = (compact_labels(r),compact_labels(g)) if use else (r,g)
        assert find_recist_slices(rr)==find_recist_slices(r)
        p = tmp_path / f'{use}.npz'
        ids = {3} if mode=='nodal125' else None
        with SparsePredictionWriter(r.shape,rr,[.7,1.1,2.5],gg,only_ids=ids) as w:
            w.reuse_zero_bytes=use
            for lab in sorted(w.prompt_ids):
                w.mark_attempted(lab)
                if lab!=66:  # empty prediction
                    for z in [0,0,8]:
                        w.write_slice(lab,z,np.ones(r.shape[1:],bool))
            rec = finalize_and_save_predictions(w,p,profiler=Phases(),postprocess='moving_centroid',
                 exempt_ids={512} if mode=='exempt' else None,nodal_lengths={3:6.25} if mode=='nodal125' else None)
        with zipfile.ZipFile(p) as f:
            runs.append((rec,{n:f.read(n) for n in f.namelist()}))
    assert runs[0]==runs[1]
