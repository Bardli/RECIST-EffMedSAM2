"""Test grid geometry and real Tiny CLI data flow, without weights or patient data."""
import csv
import hashlib
import json
import sys
from types import ModuleType

import numpy as np
import pytest

from utils.z_resampling import ZSlab, ZBatch


@pytest.mark.parametrize("dz", [.625, 1., 1.25, 1.7, 2.5, 2.999])
@pytest.mark.parametrize("lo,seed,hi", [(0, 0, 9), (2, 8, 8), (0, 4, 12), (5, 5, 5)])
def test_geometry_and_interpolated_logits(dz, lo, seed, hi):
    s = ZSlab(lo, seed, hi, dz, 3.)
    pos = s.locations()
    assert pos[s.mid] == seed and pos[0] == lo and pos[-1] == hi
    assert len(pos) <= hi - lo + 1
    np.testing.assert_allclose(pos, np.clip(seed + (np.arange(len(pos))-s.mid)*3/dz, lo, hi))
    for reverse in [False, True]:
        step = -1 if reverse else 1
        indices = range(s.mid, -1 if reverse else s.last + 1, step)
        logits = [(i, np.array([.21, 2.63, 7.53]) - abs(i-s.mid)*3) for i in indices]
        masks = list(s.restore(logits, reverse=reverse))
        assert [z for z, _ in masks] == list(range(seed, (lo if reverse else hi)+step, step))
        for z, mask in masks:
            np.testing.assert_array_equal(mask, np.array([.21, 2.63, 7.53]) > abs(z-seed)*dz)


def test_gaps_are_not_silently_accepted():
    s = ZSlab(0, 0, 9, 1, 3)
    assert list(s.restore([], reverse=True)) == []
    with pytest.raises(ValueError, match="Incomplete"):
        list(s.restore([(0, np.ones(1))], reverse=False))
    with pytest.raises(ValueError, match="order"):
        list(s.restore([(0, np.ones(1)), (2, np.ones(1))], reverse=False))


def test_shared_fractional_planes_and_cache():
    torch = pytest.importorskip("torch")
    from utils.tiny_cpu import frame_cache
    batch = ZBatch({1: ZSlab(2,6,14,1.25,3), 2: ZSlab(2,7,14,1.25,3)})
    x = np.arange(19, dtype=np.float32)[:,None,None]
    y = batch.sample(x, None)
    np.testing.assert_allclose(y.ravel(), batch.positions)
    packed = batch.sample(x[batch.needed], {p:i for i,p in enumerate(batch.needed)})
    np.testing.assert_array_equal(packed, y)

    class Predictor:
        calls = 0
        def _get_image_feature(self, state, i, n):
            return state["cached_features"][i][1]
        def forward_image(self, image):
            self.calls += 1
            return image.item()

    p = Predictor()
    with frame_cache(p) as set_offset:
        for lab in [1,2]:
            crop = batch.crop(torch.tensor(y), lab, set_offset)
            state = dict(images=crop, device="cpu", cached_features={})
            for i, expected in enumerate(batch.slabs[lab].locations()):
                assert p._get_image_feature(state, i, 1) == pytest.approx(expected)
    assert p.calls == len(batch.positions)


@pytest.mark.parametrize("arg", ["0", "-1", "nan", "inf"])
def test_bad_target(arg):
    import run_effmedsam2 as tiny
    with pytest.raises(SystemExit, match="finite and positive"):
        tiny.main(["direct","--z-spacing-mm",arg])


def test_no_mixing_with_frozen_reports():
    import run_effmedsam2 as tiny
    with pytest.raises(SystemExit, match="frozen"):
        tiny.main(["direct","--z-spacing-mm","3","--benchmark-cpu-report"])


@pytest.mark.parametrize("dz,compact,nodal", [
    (1.,False,False), (1.25,True,False), (.75,True,True), (3.,True,False), (4.,False,False)])
def test_cli_roundtrip(tmp_path, monkeypatch, dz, compact, nodal):
    torch = pytest.importorskip("torch")
    from utils.nodal import PROTOCOL
    import run_effmedsam2 as tiny

    calls = []
    class Predictor:
        def _get_image_feature(self, *args):
            raise AssertionError("unused by test double")
        def init_state(self, images, height, width):
            return len(images),height,width
        def add_new_points_or_box(self, *, inference_state, frame_idx, **kwargs):
            calls.append((inference_state[0],frame_idx))
            return frame_idx,[1],torch.ones(1,1,*inference_state[1:])
        def add_new_mask(self,state,frame_idx,**kwargs):
            return frame_idx,[1],torch.ones(1,1,*state[1:])
        def propagate_in_video(self,state,start_frame_idx,reverse):
            if reverse and start_frame_idx == 0:
                return
            for i in range(start_frame_idx, -1 if reverse else state[0], -1 if reverse else 1):
                yield i, [1], torch.ones(1,1,*state[1:])
        def reset_state(self, state):
            pass

    backend = ModuleType("efficient_track_anything.build_efficienttam")
    backend.build_efficienttam_video_predictor_npz = lambda *a,**kw: Predictor()
    monkeypatch.setitem(sys.modules,"efficient_track_anything",ModuleType("efficient_track_anything"))
    monkeypatch.setitem(sys.modules,backend.__name__,backend)
    monkeypatch.setattr(tiny,"resolve_cfg",lambda _: "synthetic")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    monkeypatch.setattr(tiny,"IMAGE_SIZE",32)
    ckpt = tmp_path / "stub.pt"
    ckpt.touch()
    rec = np.zeros((29,32,32),dtype=np.uint16)
    rec[0,6,5:18] = 2
    rec[10,18,5:18] = 19
    src = tmp_path / "toy.npz"
    np.savez(src, imgs=np.zeros_like(rec,dtype=np.int16), recist=rec, gts=rec,
             spacing=np.array([1.,1.,dz]), intensity_encoding="nifti_stored_scaled_v1",
             hu_slope=1., hu_intercept=0.)
    cli = ["-i",str(src),"--checkpoint",str(ckpt)]
    if compact:
        cli += ["--tiny-low-memory","--tiny-sparse-label-io"]
    if nodal:
        manifest = tmp_path / "nodal.json"
        manifest.write_text(json.dumps(dict(protocol=PROTOCOL, input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                                            window_sha256=None, confirmed_short_axis_ids=[19])))
        cli += ["--nodal-manifest",str(manifest)]
    else:
        cli = ["direct", *cli]
    predictions = []
    for mode in ["base","candidate"]:
        calls.clear()
        out = tmp_path / mode
        extra = [] if mode=="base" else ["--z-spacing-mm","3"]
        assert tiny.main([*cli,"-o",str(out),*extra],nodal=nodal)==0
        met = json.loads((out/"metrics/toy.metrics.json").read_text())
        with np.load(out/"predictions/toy.npz",allow_pickle=False) as pred:
            assert pred["instance_ids"].tolist()==([19] if nodal else [2,19])
            assert pred["segs"].shape[1:]==rec.shape
            np.testing.assert_allclose(pred["spacing"],[1.,1.,dz])
            assert pred["segs"].any()
            predictions.append(pred["segs"].copy())
            if mode=="candidate":
                info = met["z_resampling_v1"]
                assert json.loads(str(pred["provenance_json"]))["z_resampling_v1"]==info
                assert info["applied"] == (dz<3)
                if dz<3:
                    slabs = info["slabs"]
                    assert calls == [(slabs[str(k)]["model_frames"],slabs[str(k)]["model_seed"])
                                     for k in pred["instance_ids"]]
                    assert all(s["model_frames"]<s["input_frames"] for s in slabs.values())
                else:
                    assert calls==original_calls
            else:
                assert "z_resampling_v1" not in met
                original_calls = calls.copy()
        with (out/"results.csv").open() as f:
            assert len(next(csv.reader(f))) == 25
    # Constant positive logits must occupy the same native slices and XY disks.
    np.testing.assert_array_equal(*predictions)


def test_native_z3_dense_vs_compact(tmp_path):
    """Optional real inference with the same synthetic, overlapping lesions."""
    import os
    import subprocess
    from pathlib import Path
    ckpt = os.environ.get("TINY_TEST_CHECKPOINT")
    if not ckpt:
        pytest.skip("Requires installed EfficientTAM and TINY_TEST_CHECKPOINT")
    root = Path(__file__).resolve().parents[1]
    img = np.random.default_rng(12).integers(-500,450,(14,40,40),dtype=np.int16)
    rec = np.zeros_like(img, dtype=np.uint16)
    rec[4,12,7:20] = 2
    rec[7,24,8:21] = 19
    src = tmp_path/"toy.npz"
    np.savez(src, imgs=img, gts=rec, recist=rec, spacing=[1.,1.,1.25],
             intensity_encoding="nifti_stored_scaled_v1",hu_slope=1.,hu_intercept=0.)
    masks = []
    for name,options in [("dense",[]), ("compact",["--tiny-low-memory","--tiny-sparse-label-io"])]:
        dest = tmp_path/name
        subprocess.run([sys.executable,str(root/"run_effmedsam2.py"),"direct","-i",str(src),
                        "-o",str(dest),"--device","cpu","--checkpoint",ckpt,
                        "--require-raw-hu","--z-spacing-mm","3",*options],cwd=root,check=True)
        record = json.loads((dest/"metrics/toy.metrics.json").read_text())
        assert record["status"] == "ok" and record["z_resampling_v1"]["applied"]
        with np.load(dest/"predictions/toy.npz",allow_pickle=False) as prediction:
            assert prediction["segs"].shape==(2,*img.shape)
            assert prediction["instance_ids"].tolist()==[2,19]
            np.testing.assert_allclose(prediction["spacing"], [1.,1.,1.25])
            masks.append(prediction["segs"].copy())
    np.testing.assert_array_equal(*masks)


@pytest.mark.parametrize("dz,n,length,reason", [
    (3., 45, 40., "native_spacing"), (4., 45, 40., "native_spacing"),
    (1., 31, 19.999, "short_prompt"), (1., 31, 20., "resampled"),
    (1., 25, 30., "too_few_frames"), (2.9, 11, 30., "no_frame_reduction"),
])
def test_adaptive_guards(dz, n, length, reason):
    from utils.z_resampling import adaptive_batch
    batch, info = adaptive_batch({7: (0, n//2, n-1, length)}, dz)
    slab = info["slabs"]["7"]
    assert slab["reason"] == reason
    assert (batch is not None) == info["applied"] == (reason == "resampled")
    assert not info["mixed"]
    if batch is None:
        assert slab["model_frames"] == n and slab["model_seed"] == n//2


def test_adaptive_exact_minimum_and_overlapping_native_grid():
    from utils.z_resampling import adaptive_batch
    # Asymmetric clipped crop produces exactly 10 target frames (4 + 1 + 5).
    batch, info = adaptive_batch({3:(0, 11, 24, 20.), 9:(1, 10, 21, 14.)}, 1.)
    assert info["mixed"] and info["slabs"]["3"]["model_frames"] == 10
    assert info["slabs"]["9"]["model_frames"] == 21
    assert info["slabs"]["9"]["model_seed"] == 9
    assert batch.indices[3][4] == batch.indices[9][10]
    vol = np.arange(25, dtype=np.float32)[:, None, None]
    planes = batch.sample(vol, None)
    np.testing.assert_array_equal(batch.crop(planes, 9, None), vol[1:22])
    np.testing.assert_array_equal(batch.crop(planes, 3, None).ravel(), batch.slabs[3].locations())


def test_adaptive_cli_exclusions():
    import run_effmedsam2 as tiny
    with pytest.raises(SystemExit, match="frozen"):
        tiny.main(["direct","--adaptive-z","--benchmark-cpu-report"])
    with pytest.raises(SystemExit):
        tiny.main(["direct","--adaptive-z","--z-spacing-mm","3"])


def test_adaptive_mixed_masks_match_each_reference(tmp_path):
    """Two overlapping crops in one CPU invocation, with both integer and fractional planes."""
    import os
    import subprocess
    from pathlib import Path

    ckpt = os.environ.get("TINY_TEST_CHECKPOINT")
    if not ckpt:
        pytest.skip("Requires installed EfficientTAM and TINY_TEST_CHECKPOINT")
    root = Path(__file__).resolve().parents[1]
    image = np.random.default_rng(2024).integers(-100, 200, (29, 48, 48), dtype=np.int16)
    recist = np.zeros_like(image, dtype=np.uint16)
    recist[12, 10, 5:18] = 2
    recist[14, 33, 6:35] = 19
    src = tmp_path / "mixed.npz"
    np.savez(src, imgs=image, gts=recist, recist=recist, spacing=[1., 1., 1.25],
             intensity_encoding="nifti_stored_scaled_v1", hu_slope=1., hu_intercept=0.)
    masks = {}
    for name, flags in [("native", []), ("z3", ["--z-spacing-mm", "3"]), ("adaptive", ["--adaptive-z"])]:
        out = tmp_path / name
        subprocess.run([sys.executable, str(root / "run_effmedsam2.py"), "direct",
                        "-i", str(src), "-o", str(out), "--checkpoint", ckpt,
                        "--device", "cpu", "--require-raw-hu", "--tiny-low-memory",
                        "--tiny-sparse-label-io", *flags], cwd=root, check=True)
        with np.load(out / "predictions/mixed.npz", allow_pickle=False) as prediction:
            assert prediction["instance_ids"].tolist() == [2, 19]
            assert prediction["segs"].shape == (2, *image.shape)
            np.testing.assert_array_equal(prediction["spacing"], [1., 1., 1.25])
            masks[name] = prediction["segs"]
    info = json.loads((tmp_path / "adaptive/metrics/mixed.metrics.json").read_text())["z_resampling_v1"]
    assert info["mixed"]
    assert info["slabs"]["2"]["reason"] == "short_prompt"
    assert info["slabs"]["19"]["reason"] == "resampled"
    np.testing.assert_array_equal(masks["adaptive"][0], masks["native"][0])
    np.testing.assert_array_equal(masks["adaptive"][1], masks["z3"][1])
