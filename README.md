# UAV Orthomosaic on the Edge / 基于边缘计算的无人机正射影像实时生成

Incremental, pose-projection orthomosaic generation designed for onboard
(edge) compute: each incoming frame is inverse-projected into a persistent
mosaic canvas using its reported GNSS/IMU pose and feather-blended, so a
usable orthomosaic exists at every moment of the flight — no post-flight
batch stitching, no feature-matching stage, bounded memory.

## Method

1. **Synthetic survey stream** (`flight_stream`): a procedural ground-truth
   ortho scene (field parcels, roads, building blocks, speckle texture) is
   sampled along a lawnmower flight with configurable overlap/sidelap, yaw
   wobble, illumination gain drift, sensor noise, and reported-pose error.
   This gives exact ground truth for coverage / seam / PSNR evaluation.
2. **Incremental mosaicking** (`Mosaic.add_frame`): for each frame, compute
   the rotated footprint bounding box on the canvas, inverse-map canvas
   pixels into the frame (bilinear), and accumulate with a squared feather
   weight ramping from the footprint edge. State is two canvas-sized arrays
   (accumulator + weight): memory is O(canvas), independent of frame count.
3. **Metrics** (`evaluate`): coverage %, PSNR vs ground truth on covered
   pixels, seam MAE (new frame vs existing mosaic on overlap, before
   blending), reprojection error of reported pose, per-frame latency.
4. **Edge budget model** (`edge_budget`): analytic estimate of fps /
   latency / mosaic-state memory for Jetson Nano / Orin Nano / Orin NX /
   Raspberry Pi 5 class devices. Labelled as an estimate everywhere; it
   assumes a GPU kernel implementation and a 1.5 ms fixed per-frame
   overhead, and is *not* a substitute for on-device measurement.

## Architecture

```
src/ortho_edge.py   ground truth, flight stream, mosaicking, metrics, budget
demo.py             one-click run -> results/metrics.json + PNGs
tests/              5 unit tests (stream, coverage, pose-noise ordering,
                    seam sanity, budget monotonicity)
results/            measured outputs of the reference run
manuscript.md       preprint draft (Chinese)
```

## Run

```bash
python3 demo.py                 # reference run, seed 11, pose sigma 1.5 px
python3 demo.py --pose-sigma 3  # sensitivity
python3 tests/test_ortho_edge.py
```

Dependencies: Python 3.12, numpy; Pillow only for PNG export.

## Measured results (this CPU, reference run)

40 frames of 320×240 over a 1024×768 canvas, overlap 65%, sidelap 45%,
reported-pose sigma 1.5 px:

| metric | value |
|---|---|
| coverage | 99.72 % |
| PSNR vs ground truth (covered) | 25.73 dB |
| seam MAE mean / p95 | 8.88 / 11.54 (grey levels) |
| reprojection error mean / p95 | 2.21 / 3.70 px |
| per-frame latency mean / p95 | 24.4 / 30.0 ms (numpy CPU) |
| throughput | 40.9 fps |

Pose-sigma sweep (PSNR): 0 px → 29.52 dB; 1.5 → 25.73; 3 → 24.42;
6 → 22.84. Pose quality, not blending, is the dominant error source.
A 1920×1080-frame probe costs ~1.10 s/frame in unoptimised numpy — a GPU
kernel or downsampling stage is required at full sensor resolution; the
analytic budget table in `results/metrics.json` estimates that regime and
must be validated on device.

## Limitations

Flat-terrain (orthographic) assumption — no DEM relief displacement, no
lens distortion model, no rolling shutter; synthetic scene only, no real
flight data yet; pose is trusted (no visual refinement / bundle adjustment),
so GNSS-denied operation is out of scope for this version.

## License

AGPL-3.0 (see `LICENSE`). Copyright (C) 2026 Huangyu Rao.
