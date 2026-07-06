#!/usr/bin/env bash
# Re-run ONLY the conv arch at a lower LR (conv encoder is unstable at lr=2e-3).
# {Root1,Root2} x {seed 0..3} x {lr 5e-4, 1e-3} -> compare stability.
set -u
cd "$(dirname "$0")/.."
PY=/home/qg7/qgenv/bin/python
OUT=runs/singlemode_convlr
EPOCHS=400
SEEDS="0 1 2 3"

mkdir -p "$OUT" logs

run_gpu () {
  local gpu="$1" root="$2" lr="$3"
  for s in $SEEDS; do
    local tag="conv_${root}_lr${lr}_s${s}"
    echo "[gpu$gpu] START $tag $(date +%T)"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=. "$PY" scripts/train_singlemode.py \
      --arch conv --root "$root" --seed "$s" --epochs "$EPOCHS" --lr "$lr" \
      --out "$OUT/$tag" --device cuda:0 > "logs/${tag}.log" 2>&1
    echo "[gpu$gpu] DONE  $tag $(date +%T)"
  done
}

# GPU0: Root1 at lr 5e-4 then 1e-3 ; GPU1: Root2 at lr 5e-4 then 1e-3
( run_gpu 0 Root1 5e-4; run_gpu 0 Root1 1e-3 ) &
P0=$!
( run_gpu 1 Root2 5e-4; run_gpu 1 Root2 1e-3 ) &
P1=$!
wait $P0; wait $P1
echo "CONV-LR RUNS COMPLETE $(date +%T)"
