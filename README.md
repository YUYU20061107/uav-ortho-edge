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
real_data.py        real-flight validation (Brighton Beach sample)
error_decomposition.py  factorial seam-error decomposition (5 seeds)
parallax.py             relief-parallax sweep (canopy height field, 5 seeds)
tests/              7 unit tests (stream, coverage, pose-noise ordering,
                    seam sanity, budget monotonicity)
results/            measured outputs of the reference run
manuscript.md       preprint draft (Chinese)
```

## Run

```bash
python3 demo.py                 # reference run, seed 11, pose sigma 1.5 px
python3 demo.py --pose-sigma 3  # sensitivity
python3 tests/test_ortho_edge.py
python3 real_data.py --data /path/to/brighton_beach/images
python3 error_decomposition.py  # factorial seam-error decomposition (5 seeds)
python3 parallax.py             # relief-parallax sweep (5 seeds)
python3 make_figures.py         # figures/seam_decomposition.png from results/ JSON
python3 build_manuscript.py         # manuscript.docx/pdf from manuscript.md (python-docx + LibreOffice)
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

## Real-flight validation (Brighton Beach)

OpenDroneMap ODMdata sample `brighton_beach` (18 DJI FC300S frames,
4000x2250, EXIF GPS + XMP gimbal yaw/relative altitude ~40 m; BSD-2-Clause,
(c) 2017 Piero Toffanin; images not redistributed here). Reported-pose-only
mosaicking at GSD 0.2 m/px: covered area 13,888.9 m2, coverage 50.34% of
the rotated-footprint bounding box, seam MAE 43.14 grey levels, per-frame
latency 88.1 ms (11.4 fps, this CPU); at GSD 0.1 m/px seam 44.80, latency
295.4 ms. Road/shoreline structure aligns coherently; forest canopy ghosts.
Details: `results/real_data.json`, `results/real_mosaic.png`, manuscript
section 4.1.

## Error decomposition (why the real seam is 43, not 9)

`error_decomposition.py` switches each synthetic error source on/off
independently (5 seeds, mean seam MAE): ideal all-off 0.00; photometric-only
(gain drift + sensor noise) 6.40±0.34; heading-only (0.4 deg) 3.47±0.30;
position-only 1.5 px 6.06±0.25, rising to 12.20±0.65 at 10 px and
16.91±0.92 at 25 px. At the real run's GSD (0.2 m/px) 10/25 px correspond
to 2/5 m consumer-GPS error, yet even all-sources-on at 10 px gives only
14.33±0.49, and tripling scene texture roughness (sigma 9->27) with 10 px
position error reaches only 20.45±0.49 -- still under half the real 43.14.
So GPS position error alone does *not* explain the real seam. The prime
suspect for the residual -- canopy/building relief parallax under the
flat-terrain assumption -- was then measured directly (`parallax.py`,
canopy height field rendered at 40 m altitude, flat-ground mosaicker):
parallax alone reaches 21.21 seam MAE under dense canopy (89% cover,
10 m crowns), but on top of 10 px position error it adds almost nothing
(20.45 flat -> 20.84 at 15 m crowns, 21.92 dense). Displacement saturates:
once misregistration exceeds the texture correlation length, seam MAE is
capped by texture contrast amplitude (raising texture sigma 27->45 lifts
the seam to 27.65). The real 43.14 residual is therefore mostly scene
contrast/content, not insufficient displacement. Seam MAE is not comparable
across scenes without this decomposition. Full tables:
`results/error_decomposition.json`, `results/parallax.json`, manuscript
sections 4.2-4.3.

## Limitations

Flat-terrain (orthographic) assumption — no DEM relief displacement, no
lens distortion model, no rolling shutter; one real sample flight validated
(section 4.1), no RTK flight yet; pose is trusted (no visual refinement / bundle adjustment),
so GNSS-denied operation is out of scope for this version.

## Preprint

**Real-Time Generation of UAV Orthoimagery Based on Edge Computing: A Pose-Projection Incremental Mosaicking Method and Compute-Budget Analysis** — Huangyu Rao, Preprints.org, posted 2026-12-29.

- DOI: [10.20944/preprints202612.3083.v1](https://doi.org/10.20944/preprints202612.3083.v1)
- Public page: https://www.preprints.org/manuscript/202612.3083

## License

AGPL-3.0 (see `LICENSE`). Copyright (C) 2026 Huangyu Rao.
