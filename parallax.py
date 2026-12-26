"""Relief-parallax sweep: can canopy height explain the real seam residual?

error_decomposition.py showed rough texture + 2 m GPS error + photometric
error reaches seam MAE 20.45, under half the real flight's 43.14, and named
canopy/building relief parallax (flat-ground assumption) as prime suspect.
This script renders that parallax (make_height_map crowns, altitude 40 m as
flown) while the mosaicker still assumes flat ground, and sweeps crown
height. It also tests the texture-amplitude ceiling: once displacement
exceeds the texture correlation length, seam MAE saturates at the mean
absolute difference of two independent texture draws, so reaching 43 may
require larger per-pixel contrast as well as displacement.

Writes results/parallax.json. 5 seeds, mean +/- sd. Flat rows must reproduce
error_decomposition.json (rough_texture27_all_on_10px = 20.45).
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from ortho_edge import Mosaic, evaluate, flight_stream, make_ground_truth, make_height_map

SEEDS = [11, 12, 13, 14, 15]
OFF = dict(gain_amp=0.0, noise_sigma=0.0)
ALL_ON_10PX = dict(pose_sigma_px=10)
PARALLAX_ONLY = dict(pose_sigma_px=0, heading_sigma_deg=0,
                     yaw_wobble_sigma_deg=0, **OFF)

# name, texture_sigma, crown_height_m, n_crowns, flight_stream kwargs
CONDITIONS = [
    ("flat_all_on_10px", 27.0, 0.0, 260, ALL_ON_10PX),
    ("crown2.5m_all_on_10px", 27.0, 2.5, 260, ALL_ON_10PX),
    ("crown5m_all_on_10px", 27.0, 5.0, 260, ALL_ON_10PX),
    ("crown10m_all_on_10px", 27.0, 10.0, 260, ALL_ON_10PX),
    ("crown15m_all_on_10px", 27.0, 15.0, 260, ALL_ON_10PX),
    ("crown5m_parallax_only", 27.0, 5.0, 260, PARALLAX_ONLY),
    ("crown10m_parallax_only", 27.0, 10.0, 260, PARALLAX_ONLY),
    ("crown15m_parallax_only", 27.0, 15.0, 260, PARALLAX_ONLY),
    ("crown10m_dense_parallax_only", 27.0, 10.0, 2000, PARALLAX_ONLY),
    ("crown10m_dense_all_on_10px", 27.0, 10.0, 2000, ALL_ON_10PX),
    ("flat_texture45_all_on_10px", 45.0, 0.0, 260, ALL_ON_10PX),
    ("crown10m_texture45_all_on_10px", 45.0, 10.0, 260, ALL_ON_10PX),
]


def run_one(texture_sigma, crown_m, n_crowns, kwargs, seed):
    gt = make_ground_truth(texture_sigma=texture_sigma)
    hmap = make_height_map(crown_height_m=crown_m, n_crowns=n_crowns)
    frames = flight_stream(gt, seed=seed, height_map=hmap, altitude_m=40.0,
                           **kwargs)
    m = Mosaic(gt.shape[1], gt.shape[0])
    for fr in frames:
        m.add_frame(fr)
    out = evaluate(m, gt, frames)
    out["height_coverage_pct"] = round(float((hmap > 0.5).mean()) * 100, 2)
    out["height_mean_m_covered"] = round(
        float(hmap[hmap > 0.5].mean()) if (hmap > 0.5).any() else 0.0, 2)
    return out


def main():
    rows = []
    for name, tex, crown, n_crowns, kwargs in CONDITIONS:
        runs = [run_one(tex, crown, n_crowns, kwargs, s) for s in SEEDS]
        row = {"condition": name, "texture_sigma": tex,
               "crown_height_m": crown, "n_crowns": n_crowns,
               "altitude_m": 40.0, "seeds": SEEDS,
               "height_coverage_pct": runs[0]["height_coverage_pct"],
               "height_mean_m_covered": runs[0]["height_mean_m_covered"]}
        for key in ("seam_mae_mean", "psnr_db_covered", "coverage_pct"):
            vals = [r[key] for r in runs]
            row[key] = {"mean": round(statistics.mean(vals), 3),
                        "sd": round(statistics.pstdev(vals), 3),
                        "per_seed": vals}
        rows.append(row)
        print(f"{name:34s} seam {row['seam_mae_mean']['mean']:7.3f}"
              f" +/- {row['seam_mae_mean']['sd']:.3f}"
              f"  PSNR {row['psnr_db_covered']['mean']:6.2f}"
              f"  h_cov {row['height_coverage_pct']:.1f}%")
    out = {
        "purpose": "Test whether relief parallax (canopy crowns, flat-ground "
                   "mosaicker) closes the gap between synthetic seam MAE "
                   "20.45 (error_decomposition.json) and the real flight's "
                   "43.14 (results/real_data.json), and whether texture "
                   "contrast amplitude caps the seam once displacement "
                   "saturates.",
        "real_flight_seam_mae_mean": 43.14,
        "real_flight_altitude_m_mean": 40.04,
        "conditions": rows,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/parallax.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("wrote results/parallax.json")


if __name__ == "__main__":
    main()
