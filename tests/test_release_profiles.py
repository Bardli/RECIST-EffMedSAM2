import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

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
def test_all_profiles_parsed_by_real_clis(installed, monkeypatch, hardware, parse_cli):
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
    models = [tiny, med, nn, nn, nn]
    for job, model in zip(jobs, models):
        assert job.command[1:3] == [Path(model.__file__).name, "direct"]
    configs = [parse_cli(model, job.command[2:]) for job, model in zip(jobs, models)]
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
    assert run.execute(nn.PROFILE, args, root=installed) == 1 and called == ["run_nninteractive.py"]


def test_reject_small_keep_old_tiny_call(parse_cli):
    assert parse_cli(tiny, ["direct", "--model-size", "tiny"]).model_size == "tiny"
    with pytest.raises(SystemExit):
        parse_cli(tiny, ["direct", "--model-size", "small"])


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
    import run_effmedsam2 as eff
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
def test_nn_cli_selects_only_one_profile(installed, monkeypatch, hardware, mode, output, parse_cli):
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
        opts = parse_cli(nn, cmd[2:])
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


@pytest.mark.parametrize("existing", ["results.csv", "metrics/A.metrics.json", "predictions/A.npz", ".hidden"])
def test_direct_refuses_any_existing_artifact(tmp_path, existing):
    artifact = tmp_path / existing
    artifact.parent.mkdir(exist_ok=True)
    artifact.write_bytes(b"previous run")
    with pytest.raises(FileExistsError, match="fresh"):
        run.reserve_output(tmp_path, [Path("B.npz")])
    assert artifact.read_bytes() == b"previous run"
    assert not (tmp_path / "predictions/B.npz").exists()


def test_direct_claims_directory_once_and_rejects_duplicate_ids(tmp_path):
    out = tmp_path / "new"
    with pytest.raises(ValueError, match="Duplicate"):
        run.reserve_output(out, [Path("a/A.npz"), Path("b/A.npz")])
    assert not out.exists()
    out.mkdir()
    run.reserve_output(out, [Path("a/A.npz")])
    assert (out / "metrics").is_dir() and (out / "predictions").is_dir()
    with pytest.raises(FileExistsError):
        run.reserve_output(out, [Path("b/B.npz")])


def test_native_csv_never_replaces_a_previous_table(tmp_path):
    from utils.csv_io import write_model_csv
    csv = tmp_path / "results.csv"
    csv.write_bytes(b"previous run")
    with pytest.raises(FileExistsError):
        write_model_csv([], tmp_path)
    assert csv.read_bytes() == b"previous run"


def test_download_recovers_only_bad_weights_and_preserves_originals(tmp_path):
    import hashlib
    import os
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / "repo with spaces"
    (root / "scripts").mkdir(parents=True)
    (root / "configs").mkdir()
    script = root / "scripts/download_weights.sh"
    shutil.copy(repo / "scripts/download_weights.sh", script)
    manifest = Path("configs/weights.sha256")
    paths = [line.split()[1] for line in (repo / manifest).read_text().splitlines()]
    valid = hashlib.sha256(b"verified").hexdigest()
    (root / manifest).write_text("".join(f"{valid}  {path}\n" for path in paths))
    assets = root / "asset directory"
    for name in paths:
        path = assets / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"verified")
    bad = assets / paths[0]
    bad.write_bytes(b"damaged")
    curl = root / "curl"
    curl.write_text('#!/bin/bash\nwhile [[ "$1" != -o ]]; do shift; done\nprintf %s "$BODY" > "$2"\n')
    curl.chmod(0o755)

    def attempt(body):
        return subprocess.run(["bash", str(script), str(assets)], capture_output=True, text=True,
                              env=dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", BODY=body))

    assert attempt("bad response").returncode != 0
    assert bad.read_bytes() == b"damaged"
    assert not list(assets.rglob("*.part.*"))
    result = attempt("verified")
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("[download]") == 1
    assert bad.read_bytes() == b"verified"
    backup, = bad.parent.glob("*.backup.*/" + bad.name)
    assert backup.read_bytes() == b"damaged"
    assert attempt("not used").returncode == 0


@pytest.mark.parametrize("args,adaptive,spacing", [
    ([], False, None), (["--adaptive-z"], True, None), (["--z-spacing-mm", "3"], False, 3.0),
])
def test_tiny_profile_forwards_z_policy(installed, monkeypatch, parse_cli, args, adaptive, spacing):
    monkeypatch.setattr(run, "detect", lambda _: "cpu")
    def child(cmd, cwd):
        parsed = parse_cli(tiny, cmd[2:])
        assert parsed.adaptive_z is adaptive and parsed.z_spacing_mm == spacing
        assert parsed.tiny_low_memory and parsed.tiny_sparse_label_io
        parsed.output_dir.mkdir(parents=True)
        (parsed.output_dir / "results.csv").touch()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", child)
    monkeypatch.setattr(tiny, "execute", lambda profile, opts: run.execute(profile, opts, root=installed))
    assert tiny.main(args) == 0
