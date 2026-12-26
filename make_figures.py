#!/usr/bin/env python3
"""Figures from measured results only: results/{error_decomposition,parallax}.json -> figures/seam_decomposition.png"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
dec = {c["condition"]: c for c in json.loads((ROOT / "results/error_decomposition.json").read_text())["conditions"]}
par = {c["condition"]: c for c in json.loads((ROOT / "results/parallax.json").read_text())["conditions"]}
real = json.loads((ROOT / "results/parallax.json").read_text())["real_flight_seam_mae_mean"]

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
sel = [("ideal_all_off", "ideal"), ("photometric_only", "photo-\nmetric"),
       ("heading_only_0.4deg", "heading\n0.4°"), ("position_only_1.5px", "pos.\n1.5px"),
       ("position_only_10px_2m", "pos.\n10px/2m"), ("position_only_25px_5m", "pos.\n25px/5m"),
       ("all_on_10px_2m", "all on\n10px"), ("rough_texture27_all_on_10px", "rough tex.\nall on 10px")]
ax.bar([n for _, n in sel], [dec[k]["seam_mae_mean"]["mean"] for k, _ in sel],
       yerr=[dec[k]["seam_mae_mean"]["sd"] for k, _ in sel], capsize=3, color="#1f4e79")
ax.axhline(real, color="#c0504d", ls="--", label=f"real flight {real}")
ax.set_ylabel("seam MAE (grey levels), mean ± sd, 5 seeds")
ax.set_title("No single injected error\nreaches the real seam", fontsize=10)
ax.tick_params(axis="x", labelsize=7); ax.legend(fontsize=8, frameon=False); ax.grid(axis="y", alpha=.25)

h = [0, 2.5, 5, 10, 15]
all_on = [par[k]["seam_mae_mean"]["mean"] for k in
          ["flat_all_on_10px", "crown2.5m_all_on_10px", "crown5m_all_on_10px",
           "crown10m_all_on_10px", "crown15m_all_on_10px"]]
only_h = [5, 10, 15]
only = [par[f"crown{k}m_parallax_only"]["seam_mae_mean"]["mean"] for k in only_h]
ax2.plot(h, all_on, "o-", color="#1f4e79", label="parallax + all errors (10px)")
ax2.plot(only_h, only, "s-", color="#7fa6c9", label="parallax only")
ax2.axhline(real, color="#c0504d", ls="--", label=f"real flight {real}")
ax2.scatter([10], [par["crown10m_dense_all_on_10px"]["seam_mae_mean"]["mean"]],
            marker="*", s=140, color="#c0504d", label="dense canopy 89%, all on")
ax2.scatter([0], [par["flat_texture45_all_on_10px"]["seam_mae_mean"]["mean"]],
            marker="D", color="#555555", label="flat, texture σ=45")
ax2.set_xlabel("crown height (m), ~25% coverage, 40 m altitude")
ax2.set_ylabel("seam MAE (grey levels)")
ax2.set_title("Parallax saturates; contrast\namplitude caps the seam", fontsize=10)
ax2.legend(fontsize=7, frameon=False); ax2.grid(alpha=.25)
fig.tight_layout()
out = ROOT / "figures/seam_decomposition.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=300)
print(out, all_on, real)
