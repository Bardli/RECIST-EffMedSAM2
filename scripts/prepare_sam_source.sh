#!/usr/bin/env bash
# Only modify the pinned editable checkout, never a system Python installation.
set -euo pipefail
cd "$(dirname "$0")/.."
src=.venv-sam/src/MedSAM2
rev=333419e40353e55f4e4b191cb6cd3a238bd0b180
patch_file="$PWD/scripts/patches/efficienttam-tiny-cpu.patch"
case "${1:-}" in
  "")
    if [[ -e "$src" || -L "$src" ]]; then
      echo "Refusing to replace existing SAM source: $src" >&2
      exit 1
    fi
    git clone -q https://github.com/Bardli/MedSAM2.git "$src"
    git -C "$src" checkout -q --detach "$rev"
    ;;
  --check|--repair-cpu) ;;
  *) echo "Usage: bash scripts/prepare_sam_source.sh [--check|--repair-cpu]" >&2; exit 2 ;;
esac
if [[ ! -d "$src/.git" || "$(git -C "$src" rev-parse HEAD)" != "$rev" ]]; then
  echo "Expected the pinned MedSAM2 checkout at $src; no changes made." >&2
  exit 1
fi
if git -C "$src" apply --reverse --check "$patch_file" 2>/dev/null; then
  echo "Tiny CPU patch already present."
  exit 0
fi
if [[ "${1:-}" == --check ]]; then
  echo "Tiny CPU patch missing or incompatible. See docs/install.md." >&2
  exit 1
fi
# Do not patch over local changes to the backend.
if ! git -C "$src" diff --quiet HEAD -- efficient_track_anything/build_efficienttam.py; then
  echo "Modified EfficientTAM builder; no changes made." >&2
  exit 1
fi
git -C "$src" apply --check "$patch_file"
git -C "$src" apply "$patch_file"
git -C "$src" apply --reverse --check "$patch_file"
echo "Tiny CPU patch applied."
