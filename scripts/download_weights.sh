#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
ASSETS_DIR=${1:-"$REPO_ROOT/assets"}
MANIFEST="$REPO_ROOT/configs/weights.sha256"

mkdir -p \
  "$ASSETS_DIR/MedSAM2-RECIST/checkpoints" \
  "$ASSETS_DIR/RECIST-EffTiny-m8/checkpoints" \
  "$ASSETS_DIR/nninteractive_hf_models/models/nnInteractive_v1.0/fold_0"

# Verify each file before skipping it or replacing a damaged download.
# One writer per assets directory, also when two installations share weights.
exec 9<"$ASSETS_DIR"
flock -n 9 || { echo "Another weight download is in progress." >&2; exit 1; }
part=""
trap 'if [[ -n "$part" ]]; then rm -f -- "$part"; fi' EXIT

digest() {
  sha256sum < "$1" | cut -d " " -f1
}

download_file() {
  local url=$1 dest=$2 rel expected backup
  rel="./${dest#"$ASSETS_DIR"/}"
  expected=$(awk -v path="$rel" '$2 == path {print $1}' "$MANIFEST")
  if [[ ! "$expected" =~ ^[0-9a-f]{64}$ ]]; then
    echo "Missing or ambiguous SHA256: $rel" >&2
    exit 1
  fi
  if [[ -f "$dest" && "$(digest "$dest")" == "$expected" ]]; then
    echo "[verified] $dest"
    return 0
  fi
  if [[ -d "$dest" ]]; then
    echo "Expected a file, not a directory: $dest" >&2
    exit 1
  fi
  part=$(mktemp "$dest.part.XXXXXXXX")
  echo "[download] $url -> $dest"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "$part" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$part" "$url"
  else
    echo "Error: curl or wget is required." >&2
    exit 1
  fi
  if [[ "$(digest "$part")" != "$expected" ]]; then
    echo "SHA256 mismatch: $rel. Existing files unchanged." >&2
    exit 1
  fi
  if [[ -e "$dest" || -L "$dest" ]]; then
    backup=$(mktemp -d "$dest.backup.XXXXXXXX")
    ln -P -- "$dest" "$backup/"
    echo "[saved previous file] $backup/"
  fi
  mv -T -- "$part" "$dest"
  part=""
}

# 1. RECIST-EffMedSAM2 Tiny (m8, epoch 40) checkpoint (GitHub Release)
EFF_RELEASE_TAG="weights-v1"
download_file \
  "https://github.com/Bardli/RECIST-EffMedSAM2/releases/download/${EFF_RELEASE_TAG}/RECIST-EffTiny-m8-epoch40.pt" \
  "$ASSETS_DIR/RECIST-EffTiny-m8/checkpoints/checkpoint_40.pt"

# 2. MedSAM2 RECIST checkpoint (pinned commit)
MEDSAM2_REV="e4a6f35edd7e091619cbc0750f462f1574e23955"
download_file \
  "https://huggingface.co/wanglab/MedSAM2/resolve/${MEDSAM2_REV}/medsam2_FLARE25_RECIST_baseline.pt" \
  "$ASSETS_DIR/MedSAM2-RECIST/checkpoints/medsam2_FLARE25_RECIST_baseline.pt"

# 3. nnInteractive v1.0 official release (pinned commit)
NN_REV="3f308d751c00644e4fde6f09c600264b393b21b5"
for rel in \
  "LICENSE" \
  "dataset.json" \
  "inference_session_class.json" \
  "plans.json" \
  "fold_0/checkpoint_final.pth"; do
  download_file \
    "https://huggingface.co/MIC-DKFZ/nnInteractive/resolve/${NN_REV}/nnInteractive_v1.0/${rel}" \
    "$ASSETS_DIR/nninteractive_hf_models/models/nnInteractive_v1.0/${rel}"
done

echo ""
echo "[verify] Checking downloaded checkpoints against $MANIFEST..."
(
  cd "$ASSETS_DIR"
  grep -E 'RECIST-EffTiny-m8|MedSAM2-RECIST|nninteractive_hf_models' "$MANIFEST" | sha256sum -c -
)
