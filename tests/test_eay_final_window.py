from pathlib import Path

import numpy as np
import pytest

from utils.ct_inputs import resolve_window_npz
from utils.eay_window import EayHU, primary_sam_ct


def name(site):
    return Path(f"EAY131-123_acq2_1.2.34_seg5__{site}.npz")


def data(x):
    return dict(imgs=x, spacing=np.ones(3), direction=np.eye(3), origin=np.zeros(3),
                recist=np.zeros(x.shape, np.uint8))


@pytest.mark.parametrize("site,l,w", [
    ("lung",-600,1500), ("bone",400,1800), ("liver",40,400),
    ("pleura",40,400), ("chest_wall",40,400), ("lymph_node__roi2_cc001",40,400)])
def test_exact_uint8_window_full_and_selected(site,l,w):
    x=np.arange(-32768,32768,dtype=np.int16).reshape(4,128,128)
    obj=primary_sam_ct(data(x),name(site))
    assert isinstance(obj,EayHU) and obj.metadata()["window_site"]==site.split('__')[0]
    ref=((np.clip(x.astype(np.float32),l-w/2,l+w/2)-(l-w/2))/w*255).astype(np.uint8).astype(np.float32)/255
    np.testing.assert_array_equal(obj.window(),ref)
    np.testing.assert_array_equal(obj.window([0,3]),ref[[0,3]])


def test_float64_hu_and_ambiguous_input():
    a=np.array([[[-3024.,2.3,38.4,3056.0713]]])
    obj=primary_sam_ct(data(a),name("liver"))
    ref=((np.clip(a.astype(np.float32),-160,240)+160)/400*255).astype(np.uint8).astype(np.float32)/255
    np.testing.assert_array_equal(obj.window(),ref)
    for x in (a*0,a*np.nan):
        with pytest.raises(ValueError): primary_sam_ct(data(x),name("liver"))


def test_do_not_guess_or_override_existing_protocols():
    a=np.zeros((1,2,2),dtype=np.int16)
    for path,d in [(Path("CV_123.npz"),data(a)),(Path("renamed.npz"),data(a)),
                   (name("mystery"),data(a)),(name("bone"),{"imgs":a}),
                   (name("lung"),dict(data(a),hu_slope=2))]:
        with pytest.raises(ValueError): primary_sam_ct(d,path)
    with pytest.raises(ValueError): primary_sam_ct(data(a),name("bone"),True)
    np.testing.assert_array_equal(primary_sam_ct(data(a.astype('uint8')),name("lung")),a)
    encoded=dict(data(a),intensity_encoding=np.array("nifti_stored_scaled_v1"),hu_slope=1.,hu_intercept=0.)
    np.testing.assert_array_equal(primary_sam_ct(encoded,Path("CV_123.npz")),np.full(a.shape,0.4,np.float32))


def test_only_implicit_twins_may_be_absent(tmp_path):
    src=tmp_path/'raw'/name('bone')
    explicit=tmp_path/'window'
    assert resolve_window_npz(src,src.parent,explicit,required=False) is None
    with pytest.raises(FileNotFoundError):resolve_window_npz(src,src.parent,explicit)
