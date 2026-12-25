"""One-click demo: synthetic survey -> incremental mosaic -> metrics + edge budget.

Usage: python3 demo.py [--seed N] [--pose-sigma PX]
Writes results/metrics.json, results/mosaic.png, results/ground_truth.png and
prints a summary. All numbers are measured on this machine unless labelled
as analytic estimates (edge budget table).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from ortho_edge import Mosaic, edge_budget, evaluate, flight_stream, make_ground_truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--pose-sigma", type=float, default=1.5)
    args = ap.parse_args()

    gt = make_ground_truth()
    frames = flight_stream(gt, seed=args.seed, pose_sigma_px=args.pose_sigma)
    mosaic = Mosaic(gt.shape[1], gt.shape[0])
    for i, fr in enumerate(frames):
        mosaic.add_frame(fr)
        if (i + 1) % 10 == 0 or i == len(frames) - 1:
            print(f"frame {i+1}/{len(frames)}  coverage={mosaic.coverage()*100:.1f}%")

    metrics = evaluate(mosaic, gt, frames)
    budget = edge_budget()
    out = {"seed": args.seed, "pose_sigma_px": args.pose_sigma,
           "metrics_measured": metrics, "edge_budget_analytic_estimate": budget}
    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    try:
        from PIL import Image
        import numpy as np
        Image.fromarray(np.clip(mosaic.image(), 0, 255).astype("uint8")).save("results/mosaic.png")
        Image.fromarray(gt.astype("uint8")).save("results/ground_truth.png")
        # uncovered pixels shown magenta in a coverage overlay
        ov = np.clip(mosaic.image(), 0, 255).astype("uint8")
        ov[mosaic.weight == 0] = [255, 0, 255]
        Image.fromarray(ov).save("results/coverage_overlay.png")
    except ImportError:
        print("PIL not available, skipped PNG export")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("edge budget (analytic estimate):")
    for k, v in budget.items():
        print(f"  {k}: ~{v['est_fps']} fps, ~{v['est_latency_ms_per_frame']} ms/frame, "
              f"mosaic state {v['mosaic_state_mb_float32']} MB (float32)")


if __name__ == "__main__":
    main()
