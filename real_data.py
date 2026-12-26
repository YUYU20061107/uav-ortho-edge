"""Real-flight validation on the OpenDroneMap Brighton Beach sample set.

Dataset: OpenDroneMap/ODMdata "brighton_beach" (18 DJI FC300S frames,
4000x2250, EXIF GPS + DJI XMP gimbal yaw / relative altitude), mirrored at
github.com/OpenDroneMap/drone_dataset_brighton_beach, BSD-2-Clause
(Copyright (c) 2017 Piero Toffanin). Download the images/ folder (~62 MB)
and pass its path with --data. Images are not redistributed in this repo.

Method: EXIF lat/lon -> local ENU metres; footprint width from relative
altitude and the FC300S 94 deg diagonal FOV (16:9 crop -> ~86 deg
horizontal); frames resized to the canvas GSD and fed through the same
incremental pose-projection Mosaic as the synthetic pipeline, heading =
gimbal yaw. No visual refinement, no bundle adjustment: this measures
exactly what reported-pose-only mosaicking delivers on a real flight.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from ortho_edge import Frame, Mosaic  # noqa: E402

HFOV_DEG = 86.0  # FC300S 94 deg diagonal FOV, 16:9 crop


def read_meta(path):
    im = Image.open(path)
    gps = im.getexif().get_ifd(0x8825)
    lat = gps[2]
    lon = gps[4]
    la = float(lat[0] + lat[1] / 60 + lat[2] / 3600)
    lo = float(lon[0] + lon[1] / 60 + lon[2] / 3600)
    if gps.get(1) == "S":
        la = -la
    if gps.get(3) == "W":
        lo = -lo
    raw = open(path, "rb").read(262144).decode(errors="ignore")

    def xmp(key):
        m = re.search(key + r'="([+-]?[0-9.]+)"', raw)
        return float(m.group(1)) if m else None

    return {
        "file": os.path.basename(path),
        "lat": la,
        "lon": lo,
        "rel_alt_m": xmp("RelativeAltitude"),
        "gimbal_yaw_deg": xmp("GimbalYawDegree"),
        "gimbal_pitch_deg": xmp("GimbalPitchDegree"),
        "size": im.size,
    }


def run(data_dir, gsd=0.2, out_png=None):
    files = sorted(glob.glob(os.path.join(data_dir, "*.JPG"))
                   + glob.glob(os.path.join(data_dir, "*.jpg")))
    if not files:
        raise SystemExit(f"no JPGs in {data_dir}")
    metas = [read_meta(p) for p in files]
    lat0 = float(np.mean([m["lat"] for m in metas]))
    lon0 = float(np.mean([m["lon"] for m in metas]))
    for m in metas:
        m["east_m"] = (m["lon"] - lon0) * 111320 * math.cos(math.radians(lat0))
        m["north_m"] = (m["lat"] - lat0) * 110540
        m["footprint_w_m"] = 2 * m["rel_alt_m"] * math.tan(math.radians(HFOV_DEG / 2))
        m["footprint_h_m"] = m["footprint_w_m"] * m["size"][1] / m["size"][0]

    # tight canvas over all rotated footprint corners
    corners = []
    for m in metas:
        th = math.radians(m["gimbal_yaw_deg"])
        for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            u, v = dx * m["footprint_w_m"] / 2, dy * m["footprint_h_m"] / 2
            corners.append((m["east_m"] + u * math.cos(th) + v * math.sin(th),
                            m["north_m"] - u * math.sin(th) + v * math.cos(th)))
    min_x = min(c[0] for c in corners)
    max_x = max(c[0] for c in corners)
    min_y = min(c[1] for c in corners)
    max_y = max(c[1] for c in corners)
    W = int(math.ceil((max_x - min_x) / gsd))
    H = int(math.ceil((max_y - min_y) / gsd))
    mos = Mosaic(W, H)
    for p, m in zip(files, metas):
        fw = max(2, int(round(m["footprint_w_m"] / gsd)))
        fh = max(2, int(round(m["footprint_h_m"] / gsd)))
        img = np.asarray(Image.open(p).convert("RGB").resize((fw, fh)),
                         dtype=np.float64)
        cx = (m["east_m"] - min_x) / gsd
        cy = H - (m["north_m"] - min_y) / gsd
        yaw = m["gimbal_yaw_deg"]
        mos.add_frame(Frame(img, cx, cy, cx, cy, yaw, yaw, 1.0))

    lat = np.array(mos.frame_latency_ms)
    covered_m2 = float((mos.weight > 0).sum() * gsd * gsd)
    result = {
        "dataset": "OpenDroneMap ODMdata brighton_beach "
                   "(github.com/OpenDroneMap/drone_dataset_brighton_beach, "
                   "BSD-2-Clause, (c) 2017 Piero Toffanin)",
        "frames": len(files),
        "camera": "DJI FC300S, 4000x2250",
        "rel_alt_m_mean": round(float(np.mean([m["rel_alt_m"] for m in metas])), 2),
        "gimbal_pitch_deg_range": [min(m["gimbal_pitch_deg"] for m in metas),
                                   max(m["gimbal_pitch_deg"] for m in metas)],
        "footprint_w_m_mean": round(float(np.mean([m["footprint_w_m"] for m in metas])), 1),
        "canvas_gsd_m_per_px": gsd,
        "canvas_px": [W, H],
        "coverage_pct_of_footprint_bbox": round(mos.coverage() * 100, 2),
        "covered_area_m2": round(covered_m2, 1),
        "seam_mae_mean": round(float(np.mean(mos.seam_errors)), 2),
        "seam_mae_p95": round(float(np.percentile(mos.seam_errors, 95)), 2),
        "frame_latency_ms_mean": round(float(lat.mean()), 2),
        "frame_latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "throughput_fps_this_cpu": round(1000 / float(lat.mean()), 1),
        "notes": "Reported-pose only (EXIF GPS + XMP gimbal yaw), no visual "
                 "refinement. Seam MAE is dominated by consumer-GPS position "
                 "error over high-frequency forest canopy; road/shoreline "
                 "structure aligns coherently (see results/real_mosaic.png).",
    }
    if out_png:
        Image.fromarray(np.clip(mos.image(), 0, 255).astype(np.uint8)).save(out_png)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder of brighton_beach JPGs")
    ap.add_argument("--gsd", type=float, default=0.2)
    ap.add_argument("--out", default="results/real_data.json")
    ap.add_argument("--png", default="results/real_mosaic.png")
    a = ap.parse_args()
    res = run(a.data, a.gsd, a.png)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
