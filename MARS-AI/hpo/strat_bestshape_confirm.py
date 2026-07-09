#!/usr/bin/env python3
"""Confirm the BEST config of each width-shape (uniform, narrowing, hourglass; widening is
already the search winner) on the 4 Root2-stratified test splits, for a fair per-shape test
comparison. Reuses hpo_stratified_1M.confirm_test."""
import csv, json
import scripts.hpo_stratified_1M as H

SHAPES = ["uniform", "narrowing", "hourglass"]   # widening = confirmed.json[0]

rows = [r for r in csv.DictReader(open("runs/hpo_strat1M/results.csv")) if r["objective"] not in ("", "F")]
out = {}
# widening winner from the existing confirmation
win = json.load(open("runs/hpo_strat1M/confirmed.json"))[0]
out["widening"] = {"hidden": win["hidden"], "n_layers": win["n_layers"], "n_params": win["n_params"],
                   "val_R2": win["val_R2"], "test_mean": win["test_mean"], "cells": win["cells"]}
print(f"[widening] (winner) val={win['val_R2']:.4f} test={win['test_mean'][0]:.4f}", flush=True)

for sh in SHAPES:
    best = max((r for r in rows if r["p:shape"] == sh), key=lambda r: float(r["objective"]))
    hid = json.loads(best["m:hidden"])
    cfg = dict(hidden=hid, dropout=float(best["p:dropout"]), lr=float(best["p:lr"]),
               weight_decay=float(best["p:weight_decay"]), batch=int(best["p:batch"]),
               warmup_epochs=int(best["p:warmup_epochs"]), gamma_rel_w=float(best["p:gamma_rel_w"]),
               gamma_rel_eps=float(best["p:gamma_rel_eps"]))
    res = H.confirm_test(cfg, 400, 0.99, "cuda:0")
    out[sh] = {"hidden": hid, "n_layers": int(best["m:n_layers"]), "n_params": int(best["m:n_params"]),
               "val_R2": round(float(best["objective"]), 4), "test_mean": res["test_mean"], "cells": res["cells"]}
    print(f"[{sh}] {hid} val={float(best['objective']):.4f} -> test={res['test_mean'][0]:.4f}±{res['test_mean'][1]:.4f}", flush=True)

json.dump(out, open("runs/hpo_strat1M/bestshape_confirmed.json", "w"), indent=2)
print("saved runs/hpo_strat1M/bestshape_confirmed.json")
