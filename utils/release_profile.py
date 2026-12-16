"""Shared device, environment and output handling for a single model family."""
from __future__ import annotations

import fcntl
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Profile:
    name: str
    env: str
    script: str
    weight_prefix: str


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


def plan(root: Path, profile: Profile, *, input_path=None, output_root=None, window=None,
         prompt_mode: str | None = None) -> list[Job]:
    python = root / profile.env / "bin/python"
    hardware = detect(python)
    path = Path("configs") / hardware / f"{profile.name}.json"
    cfg = json.loads((root / path).read_text())
    if cfg["device"] != {"cpu": "cpu", "gpu": "cuda"}[hardware]:
        raise ValueError(f"Device mismatch in {path}")
    folder = Path(input_path).resolve() if input_path is not None else root / cfg["input_dir"]
    if not ((folder.is_file() and folder.suffix == ".npz") or
            (folder.is_dir() and any(p.is_file() for p in folder.glob("*.npz")))):
        raise ValueError(f"No input NPZ. Place original *.npz files directly in {folder}.")
    weights = [line.split(maxsplit=1)[1].strip().removeprefix("./")
               for line in (root / "configs/weights.sha256").read_text().splitlines() if line.strip()]
    required = [root / "assets" / w for w in weights if w.startswith(profile.weight_prefix)]
    if not required or any(not p.is_file() for p in required):
        raise ValueError(f"Missing weights for {profile.name}. Run: bash scripts/download_weights.sh")
    methods = cfg["runs"]
    if prompt_mode is not None:
        # Filter the actual device profile before checking destination directories.
        # A completed sibling mode must not block this one.
        methods = [m for m in methods
                   if ("--prompt-mode", prompt_mode) in zip(m["args"], m["args"][1:])]
        if len(methods) != 1:
            raise ValueError(f"Expected exactly one {prompt_mode!r} prompt in {path}")
    jobs = []
    for method in methods:
        dest = Path(method["output_dir"])
        output = (root / dest if output_root is None else
                  Path(output_root).resolve() / dest.relative_to("runs"))
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError(f"Output is not empty: {output}. Nothing overwritten. "
                             "Use a fresh --output-root or archive the existing result first.")
        if any(j.output == output for j in jobs):
            raise ValueError(f"Repeated output path: {output}")
        jobs.append(Job([str(python), profile.script, "direct", "-i", str(folder), "-o", str(output),
                         "--device", cfg["device"], "--num-threads", str(cfg["num_threads"]),
                         *method["args"], *(["--window", window] if window else [])], output, path))
    return jobs


def add_io_options(parser, *, input_dir=None, output_root=None):
    parser.add_argument("-i", "--input-dir", type=Path, default=input_dir,
                        help=f"input folder or NPZ (default: {input_dir or 'data/inputs'})")
    parser.add_argument("--output-root", type=Path, default=output_root,
                        help=f"root for results (default: {output_root or 'runs/'})")


def execute(profile: Profile, args, *, root=ROOT) -> int:
    try:
        out = root / "runs" if args.output_root is None else args.output_root.resolve()
        out.mkdir(parents=True, exist_ok=True)
        with (out / f".{profile.name}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"Another {profile.name} run is already using {out}.") from None
            window = getattr(args, "window", None)
            jobs = plan(root, profile, input_path=args.input_dir, output_root=args.output_root,
                        window=window, prompt_mode=getattr(args, "prompt_mode", None))
            print("Folder window: " + (window or "none (native HU)"), flush=True)
            if getattr(args, "adaptive_z", False):
                for job in jobs:
                    job.command.append("--adaptive-z")
            elif getattr(args, "z_spacing_mm", None) is not None:
                for job in jobs:
                    job.command.extend(["--z-spacing-mm", str(args.z_spacing_mm)])
            for job in jobs:
                print(f"{job.profile} → {job.output}/results.csv", flush=True)
            for job in jobs:
                rc = subprocess.run(job.command, cwd=root).returncode
                if rc or not (job.output / "results.csv").is_file():
                    print(f"Run failed: {job.output}. Inspect the case metrics.", file=sys.stderr)
                    return rc if rc > 0 else 1
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def reserve_output(out: Path, cases: list[Path]) -> None:
    """One run owns the whole directory, including the single results.csv."""
    if len({p.stem for p in cases}) != len(cases):
        raise ValueError("Duplicate input basenames: use separate run directories.")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}. Use a fresh directory for each run.")
    # Atomic claim even if concurrent runners both observed an empty directory.
    (out / "predictions").mkdir(exist_ok=False)
    (out / "metrics").mkdir(exist_ok=False)
