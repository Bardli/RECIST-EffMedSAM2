#!/usr/bin/env bash
# Prepare the editable source tree used by both SAM models in a fresh environment.
set -euo pipefail
cd "$(dirname "$0")/.."
src=.venv-sam/src/MedSAM2
if [[ -e "$src" || -L "$src" ]]; then
  echo "Refusing to replace existing SAM source: $src" >&2
  exit 1
fi
git clone -q https://github.com/Bardli/MedSAM2.git "$src"
git -C "$src" checkout -q --detach 333419e40353e55f4e4b191cb6cd3a238bd0b180
git -C "$src" apply "$PWD/scripts/patches/efficienttam-tiny-cpu.patch"
