"""Export a local model-only .pt from the published Tiny epoch-40 checkpoint."""
import argparse
import hashlib
from pathlib import Path
import torch


def export(source, dest):
    # Deliberately offline. Do not trade model identity for a smaller file.
    manifest = Path(__file__).resolve().parents[1] / "configs/weights.sha256"
    expected = next(l.split()[0] for l in manifest.read_text().splitlines()
                    if l.endswith("/RECIST-EffTiny-m8/checkpoints/checkpoint_40.pt"))
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Source does not match the published Tiny epoch-40 checkpoint")
    weights = torch.load(source, weights_only=True, mmap=True, map_location="cpu")["model"]
    # Exclusive creation: never replace training weights or a previous export.
    with dest.open("xb") as f:
        try:
            torch.save({"model": weights}, f)
            f.flush()
            saved = torch.load(dest, weights_only=True, mmap=True, map_location="cpu")["model"]
            if weights.keys() != saved.keys() or any(
                a.dtype != saved[k].dtype or not torch.equal(a, saved[k]) for k, a in weights.items()
            ):
                raise ValueError("Exported state_dict failed exact tensor comparison")
        except BaseException:
            dest.unlink()
            raise
    print(f"Verified {len(weights)} tensors; {source.stat().st_size} -> {dest.stat().st_size} bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.source, args.output)
