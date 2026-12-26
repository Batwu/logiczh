#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
size="${SIZE:-4B}"
case "$size" in
  4B) default_gpus=2 ;;
  0.6B) default_gpus=1 ;;
  *) echo 'SIZE must be 4B or 0.6B' >&2; exit 2 ;;
esac
n="${GPUS:-$default_gpus}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec python -m torch.distributed.run --standalone --nproc-per-node="$n" \
    --module logicol.train --size "$size" "$@"
