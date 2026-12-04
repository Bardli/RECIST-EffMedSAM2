"""Exercise the installed EfficientTAM NPZ builder without weights or a GPU."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("device,major,fill_area,notifies", [
    ("cpu", None, 0, False), ("cuda:0", 7, 8, True), ("cuda:0", 8, 8, False),
])
def test_optional_cuda_steps_follow_target_device(monkeypatch, capsys, device, major, fill_area, notifies):
    b = pytest.importorskip("efficient_track_anything.build_efficienttam")
    cuda_check = Mock(return_value=True)
    monkeypatch.setattr(b.torch.cuda, "is_available", cuda_check)
    monkeypatch.setattr(b.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(major=major))
    compose = Mock(return_value=SimpleNamespace(model={}))
    monkeypatch.setattr(b, "compose", compose)
    monkeypatch.setattr(b.OmegaConf, "resolve", lambda cfg: None)
    monkeypatch.setattr(b, "instantiate", Mock())
    b.build_efficienttam_video_predictor_npz("config", device=device)
    overrides = compose.call_args.kwargs["overrides"]
    assert f"++model.fill_hole_area={fill_area}" in overrides
    assert "++model.binarize_mask_from_pts_for_mem_enc=true" in overrides
    assert ("++model.compile_image_encoder=False" in overrides) == (major != 8)
    assert ("Disable torch compile" in capsys.readouterr().out) == notifies
    if device == "cpu":
        cuda_check.assert_not_called()


def test_cpu_does_not_hide_model_build_errors(monkeypatch):
    b = pytest.importorskip("efficient_track_anything.build_efficienttam")
    monkeypatch.setattr(b, "compose", Mock(side_effect=ValueError("bad model config")))
    with pytest.raises(ValueError, match="bad model config"):
        b.build_efficienttam_video_predictor_npz("config", device="cpu")
