#!/usr/bin/env python3
"""Experiment 5 — stability classification at the Spitzer (ke=1) point.

The QHDB database is censored at gamma*tau_A = 1e-6 (every stored case is unstable).
Per the MARS-F author, a family (shot, n, km, kr) whose ke=1 (Spitzer resistivity)
case is MISSING is one where the mode is *stable* at Spitzer — a clean ground-truth
stability label:

    ke=1 PRESENT -> unstable at Spitzer (gamma > 1e-6)
    ke=1 ABSENT  -> stable   at Spitzer (gamma <= 1e-6)

We predict gamma at Spitzer (seta=1) for every family by scaling a present reference
case's resistivity down to Spitzer, threshold at 1e-6, and score the classification:
confusion matrix, accuracy, stable-recall, unstable-recall, and a threshold-free
ROC-AUC (does the continuous gamma prediction *rank* stable vs unstable?).

Uses the deployed MLP or conv_enc checkpoint (../MLP/best.pt or ../conv_enc/best.pt).

    python stability_classification.py --model mlp  --root Root1 --data-root /path/to/dataset
    python stability_classification.py --model conv --root Root1 --json metrics.json --data-root /path/to/dataset
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent


def roc_auc(labels: np.ndarray, scores: np.ndarray):
    """Mann-Whitney U ROC-AUC (labels: 1=stable positive class), no sklearn dep."""
    n_pos = int(labels.sum()); n_neg = int((1 - labels).sum())
    if not (n_pos and n_neg):
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt)); np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp", choices=["mlp", "conv"])
    ap.add_argument("--root", default="Root1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model, ck = C.load_model(args.model, device)
    ri = C.root_int(args.root)
    data_root = C.find_data_root(args.data_root)

    fam = C.spitzer_families(data_root, args.root)
    labels, scores = [], []
    TP = TN = FP = FN = 0
    for (shot, n, km, kr), kes in fam.items():
        ke1_absent = 1 not in kes
        ref_ke = min(kes)
        ref_case = C.load_case(kes[ref_ke])
        g = C.predict_scalar(model, ref_case, ck, device, ri, n, key="gamma",
                             res_scale=1.0 / ref_case["seta"])  # scale to Spitzer (seta=1)
        pred_stable = g <= C.GMARG
        labels.append(int(ke1_absent)); scores.append(-g)   # higher => more stable
        if ke1_absent and pred_stable:
            TP += 1
        elif ke1_absent and not pred_stable:
            FN += 1
        elif (not ke1_absent) and (not pred_stable):
            TN += 1
        else:
            FP += 1

    labels = np.array(labels); scores = np.array(scores)
    n_stable = int(labels.sum()); n_unstable = int((1 - labels).sum())
    report = {
        "model": args.model, "root": args.root, "n_families": len(fam),
        "n_stable_at_spitzer_ke1_absent": n_stable,
        "n_unstable_at_spitzer_ke1_present": n_unstable,
        "confusion": {"TP_stable_correct": TP, "FN_stable_missed": FN,
                      "TN_unstable_correct": TN, "FP_unstable_called_stable": FP},
        "accuracy": float((TP + TN) / max(len(fam), 1)),
        "stable_recall": float(TP / max(TP + FN, 1)),
        "unstable_recall": float(TN / max(TN + FP, 1)),
        "stable_precision": float(TP / max(TP + FP, 1)),
        "roc_auc": roc_auc(labels, scores),
    }
    print(json.dumps(report, indent=2))
    print(f"\nconfusion matrix (rows=truth, cols=pred):")
    print(f"                 pred stable   pred unstable")
    print(f"  truth stable   {TP:>11}   {FN:>13}")
    print(f"  truth unstable {FP:>11}   {TN:>13}")
    print(f"\naccuracy={report['accuracy']:.3f}  stable-recall={report['stable_recall']:.3f}  "
          f"ROC-AUC={report['roc_auc']}")

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
