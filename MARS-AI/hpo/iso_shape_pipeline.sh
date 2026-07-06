#!/bin/bash
# iso-encoder shape pipeline: HP search (fixed arch) -> write config -> 4-split test
# args: $1=NAME  $2=HIDDEN(comma)  $3=GPU
set -e
cd /home/qg7/Project/CETOP/MARS-AI
NAME=$1; HIDDEN=$2; GPU=$3
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=.
PY=/home/qg7/qgenv/bin/python
LOG=runs/iso_${NAME}.log

echo "[pipeline] $NAME hidden=$HIDDEN gpu=$GPU START $(date)" > $LOG

# 1) training-HP search with architecture held fixed
$PY scripts/hpo_mlp_deephyper.py --phase fixed --fixed-hidden "$HIDDEN" \
    --max-evals 50 --epochs 150 --eval-every 10 --min-steps 30 \
    --n-initial-points 10 --seed 0 --out runs/iso_${NAME} >> $LOG 2>&1

# 2) build a single-config JSON from the search result
$PY - "$NAME" "$HIDDEN" <<'PYEOF'
import json, sys
name, hidden = sys.argv[1], sys.argv[2]
s = json.load(open(f"runs/iso_{name}/summary.json")); c = s["best_config"]
cfg = {"name": f"iso_{name}", "hidden": [int(x) for x in hidden.split(",")],
       "lr": float(c["lr"]), "weight_decay": float(c["weight_decay"]),
       "dropout": float(c["dropout"]), "batch": int(float(c["batch"])),
       "warmup": int(float(c["warmup_epochs"]))}
json.dump(cfg, open(f"runs/iso_{name}_config.json", "w"), indent=2)
print("[pipeline] config:", cfg)
PYEOF

# 3) 4-split test confirmation
$PY scripts/retrain_4split.py \
    --splits common_split_8020,split_v1,split_v2,split_v3 \
    --device cuda:0 --out runs/phase6_iso_enc \
    --config-json runs/iso_${NAME}_config.json >> $LOG 2>&1

echo "[pipeline] $NAME DONE $(date)" >> $LOG
