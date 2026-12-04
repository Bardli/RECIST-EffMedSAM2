"""Reference equality for the cold Tiny raw-HU window; native NPY values only."""
import os
from pathlib import Path
import csv
import json
import subprocess
import sys

import numpy as np
import pytest

from utils.ct_inputs import ENCODING, abdomen_image, stored_hu_input, window_hu_planes


def encoded(a, slope=1., intercept=0.):
    return dict(imgs=a, hu_slope=np.array(slope), hu_intercept=np.array(intercept),
                intensity_encoding=np.array(ENCODING))


@pytest.mark.parametrize("slope,intercept", [(1.,0.),(.9765625,-1024.),(-1.27,23.25),(1.013,-3.2)])
def test_all_int16_values(slope, intercept):
    arr = np.arange(-32768, 32768, dtype=np.int32).astype('i2').reshape(16,64,64)
    data = encoded(arr[:,::-1,:].astype('>i2'), slope, intercept)
    original = data["imgs"].tobytes()
    a = abdomen_image(data, True)
    b = window_hu_planes(stored_hu_input(data), list(range(16)))
    selected = [0, 2, 3, 9, 15]
    assert window_hu_planes(stored_hu_input(data), selected).tobytes() == a[selected].tobytes()
    assert a.shape == b.shape and a.dtype == b.dtype == np.float32 and a.tobytes() == b.tobytes()
    assert data["imgs"].tobytes() == original


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_cutoffs_and_neighbours(dtype):
    values = np.array([-160., -0., 0., 240.], dtype=dtype)
    arr = np.vstack([np.nextafter(values,-np.inf),values,np.nextafter(values,np.inf)]).reshape(3,1,4)
    data = encoded(arr)
    assert abdomen_image(data, True).tobytes() == window_hu_planes(stored_hu_input(data), [0,1,2]).tobytes()


@pytest.mark.parametrize("error", ["late_nan","late_inf","slope_0","slope_nan","intercept_inf","bad_encoding","bad_shape"])
def test_same_rejections(error):
    d = encoded(np.zeros((5, 2, 3)))
    if error in {"late_nan", "late_inf"}: d["imgs"][-1,-1,-1] = np.nan if error=="late_nan" else np.inf
    if error.startswith("slope_"): d["hu_slope"] = 0 if error=="slope_0" else np.nan
    if error=="intercept_inf": d["hu_intercept"] = np.inf
    if error=="bad_encoding": d["intensity_encoding"] = np.array("other")
    if error=="bad_shape": d["imgs"] = d["imgs"][0]
    with pytest.raises(ValueError) as baseline: abdomen_image(d, True)
    with pytest.raises(ValueError) as compact: window_hu_planes(stored_hu_input(d), [0])
    assert str(baseline.value)==str(compact.value)


@pytest.mark.parametrize("indices", [[], [0], [2], [0, 2], [0, 1, 2]])
def test_pack_only_requested_planes(monkeypatch, indices):
    data = encoded(np.arange(36, dtype=np.int16).reshape(3, 3, 4), -2., 12.)
    ref = abdomen_image(data)[indices]
    called = []
    clip = np.clip
    def trace(src, *args, **kwargs):
        called.append(src.shape)
        return clip(src, *args, **kwargs)
    monkeypatch.setattr(np, "clip", trace)
    packed = window_hu_planes(stored_hu_input(data), indices)
    assert packed.shape == ref.shape and packed.tobytes() == ref.tobytes()
    assert called == [(3, 4)] * len(indices)


@pytest.mark.parametrize("indices", [[1, 0], [1, 1], [-1], [3], [1.5], [True]])
def test_invalid_z(indices):
    with pytest.raises(ValueError, match="Z indices"):
        window_hu_planes(stored_hu_input(encoded(np.zeros((3, 2, 2)))), indices)


@pytest.mark.parametrize("dtype", ["int16", "float64"])
@pytest.mark.parametrize("indices", [[], [0]])
def test_unselected_hu_overflow_is_still_rejected(dtype, indices):
    d = encoded(np.array([0,2], dtype=dtype).reshape(2,1,1), 1e308, 0.)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="Non-finite CT intensities"):
        window_hu_planes(stored_hu_input(d), indices)


@pytest.mark.skipif(not os.getenv("TINY_TEST_CHECKPOINT"), reason="requires installed pinned SAM backend and Tiny epoch-40 checkpoint")
def test_native_cpu_cli_slab_and_warm_csv(tmp_path):
    """Two different volumes; overlapping and disjoint Z slabs, sparse original IDs."""
    root = Path(__file__).resolve().parents[1]
    inputs = tmp_path/"inputs"
    inputs.mkdir()
    for case in (0,1):
        img = np.random.default_rng(101+case).integers(-1000,900,(16,36,40),dtype=np.int16)
        rec = np.zeros_like(img, dtype=np.uint16); gt=np.zeros_like(rec)
        for lab,z,y in [(2,3,6),(17,4,17),(51,13,25)]:
            rec[z,y,8:18] = lab; gt[z-1:z+2,y-2:y+3,8:18] = lab
        np.savez_compressed(inputs/f"toy{case}.npz", **encoded(img,.9765625,-18.),
                            gts=gt, recist=rec, spacing=np.array([1.,1.,4.]))
    outputs = []
    for run, flags in [("reference",[]),("candidate",["--tiny-low-memory","--keep-model-loaded"])]:
        out = tmp_path/run
        subprocess.run([sys.executable,str(root/"run_effmedsam2.py"),"direct","-i",str(inputs),"-o",str(out),
                        "--device","cpu","--num-threads","1","--require-raw-hu","--sample-interval","0.1",
                        "--checkpoint",os.environ["TINY_TEST_CHECKPOINT"],*flags],cwd=root,check=True)
        outputs.append(out)
    a,b=outputs
    for name in ["toy0","toy1"]:
        with np.load(a/"predictions"/f"{name}.npz") as x,np.load(b/"predictions"/f"{name}.npz") as y:
            for k in ("segs","instance_ids","prediction_status","spacing","schema_version"):
                assert x[k].dtype==y[k].dtype and np.array_equal(x[k],y[k]), k
            assert x["instance_ids"].tolist()==[2,17,51] and x["segs"].any()
        records=[json.loads((p/"metrics"/f"{name}.metrics.json").read_text()) for p in outputs]
        assert 0 < records[1]["raw_hu_window_z_count"] < records[1]["raw_hu_source_z_count"] == 16
        assert "raw_hu_window_z_count" not in records[0]
        assert all(r["status"]=="ok" for r in records) and records[0]["rows"]==records[1]["rows"]
    with (a/"results.csv").open() as f,(b/"results.csv").open() as g:
        old,new=csv.DictReader(f),csv.DictReader(g)
        assert len(old.fieldnames)==25 and old.fieldnames==new.fieldnames
        rr,cc=list(old),list(new)
        fields=("case_id","lesion_id","dice_score")
        assert [[r[k] for k in fields] for r in rr]==[[r[k] for k in fields] for r in cc]
        assert len(cc)==6
        for row in cc:
            assert all(float(row[k])>0 for k in ["model_run_time","model_run_time_peak_RAM","model_run_time_AUC_RAM"])
