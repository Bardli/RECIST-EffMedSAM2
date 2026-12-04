
import numpy as np
import pytest

import run_effmedsam2 as tiny
import run_medsam2 as med
import run_nninteractive as nn
from utils.folder_ct import folder_sam_ct
from utils.windows import WINDOWS


@pytest.mark.parametrize("module", [tiny, med])
def test_folder_cli_has_one_named_choice(module, monkeypatch):
    monkeypatch.setattr(module, "execute", lambda profile, args: args.window)
    assert module.main([]) == "soft_tissue"
    for name in ["soft_tissue","lung","bone","windowed"]:
        assert module.main(["--window",name]) == name
    for values in (["--window","1500","-600"], ["--window","typo"], ["--window-width","400"]):
        with pytest.raises(SystemExit):
            module.main(values)


def test_nn_runs_by_itself_without_a_window(monkeypatch):
    monkeypatch.setattr(nn, "execute", lambda profile, args: (profile.name,vars(args)))
    name,args=nn.main([])
    assert name=="nninteractive" and "window" not in args
    with pytest.raises(SystemExit):
        nn.main(["--window","windowed"])


@pytest.mark.parametrize("name,width,level",[("soft_tissue",400,40),("lung",1500,-600),("bone",1800,400)])
def test_raw_reference_all_and_selected(name,width,level):
    assert WINDOWS[name] == (width,level)
    x=np.arange(-2048,2048,dtype=np.int16).reshape(8,32,16)
    for tagged in (False,True):
        data = {"imgs":x}
        if tagged:
            data.update(intensity_encoding=np.array("nifti_stored_scaled_v1"),hu_slope=1.5,hu_intercept=-10)
            hu=x.astype(np.float64)*1.5-10
        else:
            hu=x.astype(np.float32)
        lo=level-width/2
        expected=(np.clip(hu,lo,level+width/2)-lo)/width
        if not tagged:
            expected=(expected*255).astype(np.uint8).astype(np.float32)/255
        expected=expected.astype(np.float32)
        ct=folder_sam_ct(data,name)
        np.testing.assert_array_equal(ct.window(),expected)
        np.testing.assert_array_equal(ct.window([1,4]),expected[[1,4]])
        assert ct.metadata()["window_name"]==name
        assert (ct.metadata()["window_width_hu"],ct.metadata()["window_level_hu"])==(width,level)


def test_windowed_does_not_clip_twice():
    b=np.array([0,13,63,255],np.uint8).reshape(1,2,2)
    expected=b.astype(np.float32)/255
    for stored in (b,b.astype(np.float32),expected):
        np.testing.assert_array_equal(folder_sam_ct({"imgs":stored},"windowed"),expected)
    for win,d in [("windowed",{"imgs":b,"intensity_encoding":np.array("nifti_stored_scaled_v1")}),
                  ("soft_tissue",{"imgs":b}),("lung",{"imgs":b.astype(np.float64)}),
                  ("bone",{"imgs":b,"hu_slope":1}),("windowed",{"imgs":b.astype(np.float32)-1000})]:
        with pytest.raises(ValueError):
            folder_sam_ct(d,win)


def test_frozen_protocol_cannot_be_changed(tmp_path):
    import infer_effmedsam2, infer_medsam2
    for module in (infer_effmedsam2,infer_medsam2):
        for extra in (["--window-dir",str(tmp_path)],["--require-raw-hu"]):
            with pytest.raises(SystemExit, match="override"):
                module.main(["--window","bone",*extra])
    with pytest.raises(SystemExit, match="override"):
        infer_effmedsam2.main(["--benchmark-cpu-report","--window","lung"])
