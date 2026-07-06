#!/usr/bin/env bash
# Launch the full single-mode (n-as-input) comparison: {mlp,conv} x {Root1,Root2} x {seed 0..3}
# = 16 runs, split 8-per-GPU across 2 GPUs, run sequentially within each GPU.
#
#   bash scripts/run_singlemode.sh
#
set -u
cd "$(dirname "$0")/.."
PY=/home/qg7/qgenv/bin/python
OUT=runs/singlemode
EPOCHS=400
SEEDS="0 1 2 3"

mkdir -p "$OUT" logs

# GPU 0 handles Root1 (both arches, all seeds); GPU 1 handles Root2.
run_gpu () {
  local gpu="$1" root="$2"
  for arch in mlp conv; do
    for s in $SEEDS; do
      local tag="${arch}_${root}_s${s}"
      echo "[gpu$gpu] START $tag $(date +%T)"
      CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=. "$PY" scripts/train_singlemode.py \
        --arch "$arch" --root "$root" --seed "$s" --epochs "$EPOCHS" \
        --out "$OUT/$tag" --device cuda:0 > "logs/${tag}.log" 2>&1
      echo "[gpu$gpu] DONE  $tag $(date +%T)"
    done
  done
}

run_gpu 0 Root1 &
PID0=$!
run_gpu 1 Root2 &
PID1=$!

wait $PID0
wait $PID1
echo "ALL RUNS COMPLETE $(date +%T)"
PYTHONPATH=. "$PY" scripts/aggregate_singlemode.py --runs-dir "$OUT" | tee "$OUT/summary.txt"
