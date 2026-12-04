"""Parity of the opt-in CPU path with the release contract; no patient data."""
import json
import numpy as np
import pytest
from contextlib import nullcontext
from utils.storage import IndependentPredictionWriter
from utils.tiny_cpu import SparsePredictionWriter, frame_cache
from utils.postprocess import finalize_and_save_predictions


class Phases:
    def phase(self, name):
        return nullcontext()

    def lesion_postprocess(self, label):
        return nullcontext()


@pytest.mark.parametrize('mode', ['none', 'moving_centroid', 'exempt', 'nodal'])
@pytest.mark.parametrize('with_gt', [False, True])
def test_independent_sparse_parity(tmp_path, mode, with_gt):
    shape = (9, 20, 24)
    gt = np.zeros(shape, 'uint16')
    gt[3:5, 2:9, 3:12] = 15
    gt[2:4, 10:14, 11:16] = 91
    gt[8, 1, 1] = 100  # no RECIST
    rec = np.zeros_like(gt)
    rec[3, 5, 4:11] = 15
    rec[3, 12, 11:16] = 91
    rec[6, 7, 6:11] = 77  # attempted empty
    gt[6, 7, 6:11] = 77
    receipts = []
    arrays = []
    for cls in [IndependentPredictionWriter, SparsePredictionWriter]:
        path = tmp_path / (cls.__name__ + '.npz')
        ids = {15} if mode == 'nodal' else None
        with cls(shape, rec, [0.8, 1.2, 2.0], gt if with_gt else None, only_ids=ids) as w:
            pred = np.ones(shape[1:], dtype=bool)
            for lab in w.prompt_ids:
                w.mark_attempted(lab)
                if lab != 77:
                    for z in (2, 3, 3, 5):
                        w.write_slice(lab, z, pred)
            if cls is SparsePredictionWriter:
                assert set(w.channels[15].planes) == {2, 3, 5}
                assert not w.channels[15][0].flags.writeable
            finalize_and_save_predictions(w, path, profiler=Phases(), postprocess='none' if mode=='none' else 'moving_centroid',
                                          nodal_lengths={15:6.75} if ids else None,
                                          exempt_ids={91} if mode=='exempt' else None)
        with np.load(path,allow_pickle=False) as ar:
            receipts.append(json.loads(str(ar['provenance_json'])))
            arrays.append({k: ar[k] for k in ar.files if k != 'provenance_json'})
    assert receipts[0] == receipts[1]
    for k in arrays[0]:
        np.testing.assert_array_equal(arrays[0][k], arrays[1][k])


def test_feature_cache_absolute_z_and_cleanup():
    torch = pytest.importorskip('torch')
    class Predictor:
        calls = 0
        def forward_image(self, image):
            self.calls += 1
            return image.sum().item()
        def _get_image_feature(self, state, frame_idx, batch_size):
            return state['cached_features'][frame_idx][1]

    p = Predictor()
    with pytest.raises(RuntimeError, match='end'), frame_cache(p) as slab:
        for offset, vals in [(5,[5,6]), (6,[6,7]), (17,[17,18])]:
            slab(offset)
            state = dict(images=torch.tensor(vals), device='cpu', cached_features={})
            for i,v in enumerate(vals):
                assert p._get_image_feature(state,i,1)==v
        assert p.calls==5
        raise RuntimeError('end')
    assert '_get_image_feature' not in vars(p)
    with frame_cache(p) as slab:
        slab(5)
        state=dict(images=torch.tensor([99]),device='cpu',cached_features={})
        assert p._get_image_feature(state,0,1)==99


def test_reject_non_tiny_or_gpu_or_implicit_warm():
    from run_effmedsam2 import main
    for args in (['--tiny-low-memory','--model-size','small'], ['--tiny-low-memory','--device','cuda'],
                 ['--keep-model-loaded']):
        with pytest.raises(SystemExit):
            main(["direct", *args])
