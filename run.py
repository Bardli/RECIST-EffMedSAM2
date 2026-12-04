"""Run the release profiles. Inference dependencies live in the model venvs."""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Keep the launcher independent of the shell's Python packages and activation.
MODELS = {
    "tiny": (".venv-sam", "infer_effmedsam2.py", "RECIST-EffTiny-m8/"),
    "medsam2": (".venv-sam", "infer_medsam2.py", "MedSAM2-RECIST/"),
    "nninteractive": (".venv-nn", "infer_nninteractive.py", "nninteractive_hf_models/"),
}
PROBE = ("import json, torch; print(json.dumps([torch.__version__,torch.version.cuda,"
         "torch.cuda.is_available()]))")


def detect(python: Path) -> str:
    if not python.is_file():
        raise ValueError(f"Missing environment: {python}. See docs/install.md.")
    result = subprocess.run([str(python), "-c", PROBE], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"Cannot load PyTorch in {python}: {result.stderr.strip()}")
    version, build, available = json.loads(result.stdout)
    profile = "gpu" if build and available else "cpu"
    reason = "CUDA device visible" if profile == "gpu" else (
        "CUDA build, no usable CUDA device" if build else "no CUDA build")
    print(f"{python.parent.parent.name}: torch {version} → {profile} ({reason})", flush=True)
    return profile


@dataclass
class Job:
    command: list[str]
    output: Path
    profile: Path


def plan(root: Path, families) -> list[Job]:
    devices, jobs = {}, []
    weights = [line.split(maxsplit=1)[1].strip().removeprefix("./")
               for line in (root / "configs/weights.sha256").read_text().splitlines() if line.strip()]
    for family in families:
        env, script, prefix = MODELS[family]
        python = root / env / "bin/python"
        if env not in devices:
            devices[env] = detect(python)
        hardware = devices[env]
        path = Path("configs") / hardware / f"{family}.json"
        cfg = json.loads((root / path).read_text())
        if cfg["device"] != {"cpu": "cpu", "gpu": "cuda"}[hardware]:
            raise ValueError(f"Device mismatch in {path}")
        folder = root / cfg["input_dir"]
        if not any(p.is_file() for p in folder.glob("*.npz")):
            raise ValueError(f"No input NPZ. Place original *.npz files directly in {folder}.")
        required = [root / "assets" / w for w in weights if w.startswith(prefix)]
        if not required or any(not p.is_file() for p in required):
            raise ValueError(f"Missing weights for {family}. Run: bash scripts/download_weights.sh")
        for method in cfg["runs"]:
            output = root / method["output_dir"]
            if output.exists() and (not output.is_dir() or any(output.iterdir())):
                raise ValueError(f"Output is not empty: {output}. Nothing overwritten. "
                                 "Archive the previous run before starting a fresh run.")
            if any(j.output == output for j in jobs):
                raise ValueError(f"Repeated output path: {output}")
            jobs.append(Job([str(python), script, "-i", str(folder), "-o", str(output),
                             "--device", cfg["device"], "--num-threads", str(cfg["num_threads"]),
                             *method["args"]], output, path))
    return jobs


def main(argv=None, root=ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=MODELS, help="optional: run only this family")
    family = parser.parse_args(argv).model
    try:
        (root / "runs").mkdir(exist_ok=True)
        # Protect the check-then-run against two simultaneous quickstarts.
        with (root / "runs/.quickstart.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Another quickstart is already running here.") from None
            jobs = plan(root, [family] if family else list(MODELS))
            for job in jobs:
                print(f"{job.profile} → {job.output.relative_to(root)}/results.csv", flush=True)
            for job in jobs:
                rc = subprocess.run(job.command, cwd=root).returncode
                if rc or not (job.output / "results.csv").is_file():
                    print(f"Run failed: {job.output}. Check its metrics; subsequent runs not started.",
                          file=sys.stderr)
                    return rc if rc > 0 else 1
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
