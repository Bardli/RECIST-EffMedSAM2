import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from infer_effmedsam2 import build_parser as tiny_parser
from infer_medsam2 import build_parser as med_parser
from infer_nninteractive import build_parser as nn_parser
from utils import release_profile as run
import run_effmedsam2 as tiny
import run_medsam2 as med
import run_nninteractive as nn
from utils.eay_window import native_nn_ct


@pytest.mark.parametrize("build,available,profile", [
    (None, False, "cpu"), (None, True, "cpu"), ("12.8", False, "cpu"), ("12.8", True, "gpu"),
])
def test_detects_in_target_interpreter(tmp_path, monkeypatch, build, available, profile):
    py = tmp_path / "python"
    py.touch()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    def invoke(cmd, **kwargs):
        assert cmd[0] == str(py) and "env" not in kwargs  # inherit scheduler mask
        return SimpleNamespace(stdout=json.dumps(["test", build, available]), returncode=0)
    monkeypatch.setattr(subprocess, "run", invoke)
    assert run.detect(py) == profile


def test_broken_env_is_not_cpu_fallback(tmp_path, monkeypatch):
    py = tmp_path / "python"
    with pytest.raises(ValueError, match="Missing environment"):
        run.detect(py)
    py.touch()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k:
                        SimpleNamespace(stderr="libtorch import error", returncode=1))
    with pytest.raises(ValueError, match="libtorch"):
        run.detect(py)


@pytest.fixture
def installed(tmp_path):
    shutil.copytree(run.ROOT / "configs", tmp_path / "configs")
    for line in (tmp_path / "configs/weights.sha256").read_text().splitlines():
        dst = tmp_path / "assets" / line.split()[1]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.touch()
    d = tmp_path / "data/inputs"
    d.mkdir(parents=True)
    (d / "case.npz").touch()
    return tmp_path


@pytest.mark.parametrize("hardware", ["cpu", "gpu"])
def test_all_profiles_parsed_by_real_clis(installed, monkeypatch, hardware):
    seen = []
    def detect(python):
        seen.append(python.parent.parent.name)
        return hardware
    monkeypatch.setattr(run, "detect", detect)
    jobs = [job for module in (tiny, med, nn) for job in run.plan(installed, module.PROFILE,
            window=None if module is nn else "soft_tissue")]
    assert seen == [".venv-sam", ".venv-sam", ".venv-nn"]
    assert [j.output.name for j in jobs] == ["EffMedSAM2", "MedSAM2", "nnInteractive_box",
                                             "nnInteractive_point", "nnInteractive_scribble"]
    configs = [p().parse_args(j.command[2:]) for j,p in zip(jobs, [tiny_parser, med_parser] + [nn_parser]*3)]
    for job, cfg in zip(jobs, configs):
        assert cfg.input_dir == installed / "data/inputs" and cfg.output_dir == job.output
        assert cfg.output_dir.parent == installed / "runs" / hardware
        assert cfg.device == ("cpu" if hardware == "cpu" else "cuda") and cfg.gpu_index is None
        assert cfg.num_threads == 1 and not cfg.overwrite
    tiny_config = configs[0]
    assert tiny_config.tiny_low_memory == tiny_config.tiny_sparse_label_io == (hardware == "cpu")
    assert tiny_config.postprocess == "moving_centroid" and not tiny_config.keep_model_loaded
    assert [n.prompt_mode for n in configs[2:]] == ["box", "3pt_25", "line"]
    assert all(n.interaction == "batch" and n.native_ct_only for n in configs[2:])


def test_missing_weight_or_occupied_path_preflight_all_nn_prompts(installed, monkeypatch):
    monkeypatch.setattr(run, "detect", lambda _: "cpu")
    jobs = run.plan(installed, nn.PROFILE)
    last = jobs[-1].output
    last.mkdir(parents=True)
    (last / "keep.csv").write_text("preserve")
    with pytest.raises(ValueError, match="not empty"):
        run.plan(installed, nn.PROFILE)
    assert (last / "keep.csv").read_text() == "preserve" and not jobs[0].output.exists()
    next(installed.glob("assets/**/checkpoint_final.pth")).unlink()
    with pytest.raises(ValueError, match="Missing weights for nninteractive"):
        run.plan(installed, nn.PROFILE)


def test_failed_case_stops_followup(installed, monkeypatch):
    monkeypatch.setattr(run, "detect", lambda _: "cpu")
    called = []
    def fail(cmd, cwd):
        called.append(cmd[1])
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(subprocess, "run", fail)
    args = SimpleNamespace(input_dir=None, output_root=None)
    assert run.execute(nn.PROFILE, args, root=installed) == 1 and called == ["infer_nninteractive.py"]


def test_reject_small_keep_old_tiny_call():
    assert tiny_parser().parse_args(["--model-size", "tiny"]).model_size == "tiny"
    with pytest.raises(SystemExit):
        tiny_parser().parse_args(["--model-size", "small"])


def test_nn_release_native_only():
    x = np.array([[[-1000, 0, 500]]], dtype=np.int16)
    case = Path("EAY131-1_acq1_1.2_seg1__lung.npz")
    data = dict(imgs=x,spacing=[],origin=[],direction=[],recist=[])
    assert native_nn_ct(data, case) is x
    for img, path in [(x.astype("uint8"), case), (x.astype("float32"), case), (x, Path("renamed.npz"))]:
        with pytest.raises(ValueError):
            native_nn_ct(dict(data, imgs=img), path)
    tagged = dict(data, intensity_encoding=np.array("nifti_stored_scaled_v1"),hu_slope=2.,hu_intercept=-10.)
    np.testing.assert_array_equal(native_nn_ct(tagged, case), x.astype(float)*2-10)


def test_cfg_cannot_relabel_another_architecture(tmp_path, monkeypatch):
    import infer_effmedsam2 as eff
    cfg = tmp_path / eff.DEFAULT_CFG
    cfg.parent.mkdir()
    cfg.write_text("arch: tiny")
    monkeypatch.setattr(eff.importlib, "import_module", lambda _: SimpleNamespace(__file__=str(tmp_path / "__init__.py")))
    assert eff.resolve_cfg(None) == "/" + str(cfg)
    other = tmp_path / "custom.yaml"
    other.write_text("arch: other")
    with pytest.raises(ValueError, match="Tiny architecture"):
        eff.resolve_cfg(str(other))
    other.write_bytes(cfg.read_bytes())
    assert eff.resolve_cfg(str(other)) == eff.resolve_cfg(None)


@pytest.mark.parametrize("hardware", ["cpu", "gpu"])
@pytest.mark.parametrize("mode,output", [("box", "nnInteractive_box"),
                                        ("3pt_25", "nnInteractive_point"),
                                        ("line", "nnInteractive_scribble")])
def test_nn_cli_selects_only_one_profile(installed, monkeypatch, hardware, mode, output):
    monkeypatch.setattr(run, "detect", lambda _: hardware)
    # Pretend both unrelated prompts have already completed.
    untouched = []
    for sibling in ["nnInteractive_box", "nnInteractive_point", "nnInteractive_scribble"]:
        if sibling != output:
            path = installed / "runs" / hardware / sibling / "results.csv"
            path.parent.mkdir(parents=True)
            path.write_text("previous")
            untouched.append(path)
    calls = []
    def child(cmd, cwd):
        opts = nn_parser().parse_args(cmd[2:])
        assert cwd == installed and opts.input_dir == installed / "data/inputs"
        assert opts.device == ("cuda" if hardware == "gpu" else "cpu")
        assert opts.prompt_mode == mode and opts.native_ct_only and opts.interaction == "batch"
        assert opts.output_dir == installed / "runs" / hardware / output
        opts.output_dir.mkdir(parents=True)
        (opts.output_dir / "results.csv").write_text("new")
        calls.append(mode)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", child)
    monkeypatch.setattr(nn, "execute", lambda p,a: run.execute(p, a, root=installed))
    assert nn.main(["--prompt-mode", mode]) == 0
    # Repeating the same command must not re-run or overwrite that prompt.
    assert nn.main(["--prompt-mode", mode]) == 1
    assert calls == [mode] and all(p.read_text() == "previous" for p in untouched)


@pytest.mark.parametrize("runner,option,flag,default,override", [
    (tiny, "window", "--window", "soft_tissue", "lung"),
    (med, "window", "--window", "soft_tissue", "windowed"),
    (nn, "prompt_mode", "--prompt-mode", None, "3pt_25"),
])
def test_launcher_main_defaults_and_cli_overrides(monkeypatch, tmp_path, runner, option, flag, default, override):
    seen = []
    monkeypatch.setattr(runner, "execute", lambda profile, args: seen.append(args) or 0)
    assert runner.main([]) == 0
    assert (seen[-1].input_dir, seen[-1].output_root, getattr(seen[-1], option)) == (None, None, default)
    inputs, outputs = tmp_path / "inputs", tmp_path / "results"
    assert runner.main(["-i", str(inputs), "--output-root", str(outputs), flag, override]) == 0
    assert (seen[-1].input_dir, seen[-1].output_root, getattr(seen[-1], option)) == (inputs, outputs, override)
