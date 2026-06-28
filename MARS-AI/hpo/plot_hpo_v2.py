#!/usr/bin/env python3
"""Scaled-budget HPO trajectory (v2): presets (50 evals) and option1 (150 evals)
best-so-far vs search iteration, with the 20-eval demonstration best marked.

Self-contained — reads results/{presets,option1}_v2_results.csv, writes plots/.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = {"presets": ("results/presets_v2_results.csv", 0.9642, "tab:blue", "presets (50 evals)"),
        "option1": ("results/option1_v2_results.csv", 0.9569, "tab:orange", "option1 (150 evals)")}


def main():
    out = HERE / "plots"; out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for ph, (csv, old_best, c, lab) in RUNS.items():
        d = pd.read_csv(HERE / csv).sort_values("job_id").reset_index(drop=True)
        d["eval"] = np.arange(1, len(d) + 1)
        d["obj"] = d["objective"].clip(lower=-0.05)
        bsf = d["obj"].cummax()
        ax.scatter(d["eval"], d["obj"], s=14, color=c, alpha=0.3)
        ax.step(d["eval"], bsf, where="post", color=c, lw=2.2,
                label=f"{lab} — best {bsf.iloc[-1]:.4f}")
        ax.axhline(old_best, color=c, ls="--", lw=1.2, alpha=0.7)
        ax.text(len(d) * 0.55, old_best - 0.0016, f"20-eval best {old_best:.4f}",
                color=c, fontsize=8)
        ax.scatter([bsf.values.argmax() + 1], [bsf.max()], color=c, marker="*",
                   s=200, edgecolor="k", linewidth=0.5, zorder=5)
    ax.set_xlabel("HPO evaluation (search iteration)")
    ax.set_ylabel("validation accuracy  (mean R² over 10 cells)")
    ax.set_title("Scaled-budget HPO (solid = best-so-far) vs 20-eval demo (dashed)")
    ax.set_ylim(0.90, 0.972); ax.grid(alpha=0.3); ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "hpo_v2_trajectory.png", dpi=150)
    print("saved", out / "hpo_v2_trajectory.png")
    for ph, (csv, old, *_ ) in RUNS.items():
        d = pd.read_csv(HERE / csv)
        print(f"{ph}: 20-eval {old:.4f} -> scaled {d['objective'].max():.4f}  "
              f"(+{d['objective'].max()-old:.4f})")


if __name__ == "__main__":
    main()
