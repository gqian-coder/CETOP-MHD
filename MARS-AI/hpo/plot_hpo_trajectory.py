#!/usr/bin/env python3
"""Plot the DeepHyper HPO search process for the MLP surrogate: validation
accuracy (mean R2) vs search iteration, per phase, with the best-so-far curve.

Reads results/{presets,option1,option2}_results.csv and writes:
  plots/hpo_trajectory.png   best-so-far accuracy over evaluations
  plots/hpo_summary.png      per-eval scatter + best-so-far, per phase
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PHASES = {"presets": "Phase 2 — presets (Model A–E)",
          "option1": "Option 1 — depth × width × shrink",
          "option2": "Option 2 — per-layer widths (NAS)"}
COLORS = {"presets": "tab:blue", "option1": "tab:orange", "option2": "tab:green"}


def load(phase):
    df = pd.read_csv(HERE / "results" / f"{phase}_results.csv")
    df = df.sort_values("job_id").reset_index(drop=True)
    df["eval"] = np.arange(1, len(df) + 1)
    df["obj"] = df["objective"].clip(lower=-0.05)      # failed trials -> -1; clip for display
    df["best_so_far"] = df["obj"].cummax()
    return df


def main():
    out = HERE / "plots"; out.mkdir(parents=True, exist_ok=True)
    data = {ph: load(ph) for ph in PHASES}

    # ── Figure 1: combined best-so-far trajectory (the HPO "process" plot) ──
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for ph, df in data.items():
        c = COLORS[ph]
        ax.scatter(df["eval"], df["obj"], s=22, color=c, alpha=0.35)        # each trial
        ax.step(df["eval"], df["best_so_far"], where="post", color=c, lw=2.2,
                label=f"{PHASES[ph]}  (best {df['best_so_far'].iloc[-1]:.4f})")
        ax.scatter([df["eval"].iloc[df["best_so_far"].values.argmax()]],
                   [df["best_so_far"].max()], color=c, marker="*", s=180, zorder=5,
                   edgecolor="k", linewidth=0.5)
    # hand-tuned baseline reference (deployed unified MLP, val ≈ matches test 0.9949 R1)
    ax.axhline(0.9642, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(0.4, 0.9648, "best preset (arch E)", color="gray", fontsize=8)
    ax.set_xlabel("HPO evaluation (search iteration)")
    ax.set_ylabel("validation accuracy  (mean R² over 10 root×target cells)")
    ax.set_title("DeepHyper CBO search — accuracy increases with search iterations")
    ax.set_ylim(0.85, 0.97)
    ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "hpo_trajectory.png", dpi=150)
    print("saved", out / "hpo_trajectory.png")

    # ── Figure 2: per-phase panels (scatter + best-so-far + 1-R² on log) ──
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (ph, df) in zip(axes, data.items()):
        c = COLORS[ph]
        ax.scatter(df["eval"], df["obj"], s=26, color=c, alpha=0.4, label="trial")
        ax.step(df["eval"], df["best_so_far"], where="post", color=c, lw=2.2,
                label="best-so-far")
        ax.set_title(PHASES[ph], fontsize=10)
        ax.set_xlabel("evaluation"); ax.set_ylim(0.85, 0.97); ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("validation mean R²")
    fig.suptitle("HPO search trajectory per phase (val accuracy vs iteration)", y=1.02)
    fig.tight_layout(); fig.savefig(out / "hpo_summary.png", dpi=150, bbox_inches="tight")
    print("saved", out / "hpo_summary.png")


if __name__ == "__main__":
    main()
