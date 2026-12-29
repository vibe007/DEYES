#!/bin/bash
# Download the DEYES checkpoints (fp32 and INT8) and NPPD's perceptual-loss network (needed for training only) into weights/.
set -euo pipefail
cd "$(dirname "$0")/../weights"
# DEYES_WEIGHTS_URL: another folder address for the DEYES files; the file name is appended
hf=${DEYES_WEIGHTS_URL:-https://huggingface.co/vv1233/DEYES/resolve/main}
# macOS: bash 3.2 has no associative arrays, and sha256sum may be missing
for f in deyes_default.pt deyes_default_qat.pt deyes_interactive.pt deyes_interactive_qat.pt perceptual_segm.pt; do
  case $f in
    perceptual_segm.pt) url=https://raw.githubusercontent.com/balintio/nppd/main/src/loss/perceptual_segm.pt ;;
    *) url=$hf/$f ;;
  esac
  [ -s "$f" ] && continue
  curl -L --fail -o "$f.part" "$url" || { echo "could not download $f: put it into weights/ by hand, then run this script again" >&2; exit 1; }
  mv "$f.part" "$f"
done
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
