"""Factorial error decomposition: which error source makes the seam?

Motivation: the real Brighton Beach flight shows seam MAE 43.14 grey levels
vs 8.88 in the synthetic reference run. Attributing that gap to consumer-GPS
position error alone is a claim; this script tests it by switching each
error source on/off independently (position / heading / photometric) and by
injecting consumer-GPS-scale position error (at the real run's GSD of
0.2 m/px, sigma 5/10/15/25 px = 1/2/3/5 m) and rougher scene texture.

Writes results/error_decomposition.json. All numbers measured; 5 seeds,
mean +/- sd. Default flight_stream behaviour is unchanged (switches default
to the reference configuration), so the reference row must reproduce the
demo numbers (seam 8.881, PSNR 25.73 at seed 11).
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from ortho_edge import Mosaic, evaluate, flight_stream, make_ground_truth

SEEDS = [11, 12, 13, 14, 15]
OFF = dict(gain_amp=0.0, noise_sigma=0.0)

CONDITIONS = [
    # name, texture_sigma, flight_stream kwargs
    ("ideal_all_off", 9.0, dict(pose_sigma_px=0, heading_sigma_deg=0,
                                yaw_wobble_sigma_deg=0, **OFF)),
    ("photometric_only", 9.0, dict(pose_sigma_px=0, heading_sigma_deg=0)),
    ("heading_only_0.4deg", 9.0, dict(pose_sigma_px=0, **OFF)),
    ("position_only_1.5px", 9.0, dict(pose_sigma_px=1.5, heading_sigma_deg=0, **OFF)),
    ("position_only_5px_1m", 9.0, dict(pose_sigma_px=5, heading_sigma_deg=0, **OFF)),
    ("position_only_10px_2m", 9.0, dict(pose_sigma_px=10, heading_sigma_deg=0, **OFF)),
    ("position_only_15px_3m", 9.0, dict(pose_sigma_px=15, heading_sigma_deg=0, **OFF)),
    ("position_only_25px_5m", 9.0, dict(pose_sigma_px=25, heading_sigma_deg=0, **OFF)),
    ("reference_all_on_1.5px", 9.0, dict()),
    ("all_on_10px_2m", 9.0, dict(pose_sigma_px=10)),
    ("rough_texture27_pos0", 27.0, dict(pose_sigma_px=0, heading_sigma_deg=0, **OFF)),
    ("rough_texture27_pos10px", 27.0, dict(pose_sigma_px=10, heading_sigma_deg=0, **OFF)),
    ("rough_texture27_all_on_10px", 27.0, dict(pose_sigma_px=10)),
]


def run_one(texture_sigma, kwargs, seed):
    gt = make_ground_truth(texture_sigma=texture_sigma)
    frames = flight_stream(gt, seed=seed, **kwargs)
    m = Mosaic(gt.shape[1], gt.shape[0])
    for fr in frames:
        m.add_frame(fr)
    return evaluate(m, gt, frames)


def main():
    rows = []
    for name, tex, kwargs in CONDITIONS:
        runs = [run_one(tex, kwargs, s) for s in SEEDS]
        row = {"condition": name, "texture_sigma": tex, "kwargs": kwargs,
               "seeds": SEEDS}
        for key in ("seam_mae_mean", "psnr_db_covered", "coverage_pct"):
            vals = [r[key] for r in runs]
            row[key] = {"mean": round(statistics.mean(vals), 3),
                        "sd": round(statistics.pstdev(vals), 3),
                        "per_seed": vals}
        rows.append(row)
        print(f"{name:32s} seam {row['seam_mae_mean']['mean']:7.3f}"
              f" +/- {row['seam_mae_mean']['sd']:.3f}"
              f"  PSNR {row['psnr_db_covered']['mean']:6.2f}"
              f"  cov {row['coverage_pct']['mean']:.2f}%")
    out = {
        "purpose": "Factorial decomposition of seam error; test whether "
                   "consumer-GPS-scale position error alone can explain the "
                   "real-flight seam MAE of 43.14 (results/real_data.json).",
        "gsd_m_per_px_real_run": 0.2,
        "real_flight_seam_mae_mean": 43.14,
        "conditions": rows,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/error_decomposition.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("wrote results/error_decomposition.json")


if __name__ == "__main__":
    main()
