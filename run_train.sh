#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source research/p5v/env.sh
if [[ $# != 1 ]]; then echo "Usage: bash run_train.sh {mfnet|nyu|mcubes|all}" >&2; exit 2; fi
case "$1" in
  all) domains=(mfnet nyu mcubes);;
  mfnet|nyu|mcubes) domains=("$1");;
  *) echo "Unknown dataset: $1" >&2; exit 2;;
esac
for domain in "${domains[@]}"; do
  python tools/run.py train "$domain"
done
