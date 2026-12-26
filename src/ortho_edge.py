"""Edge-computing UAV orthomosaic: synthetic stream + incremental pose-projection mosaicking.

Pipeline (runs on CPU, numpy only):
  synthetic ground-truth ortho canvas -> lawnmower flight frames (pose, overlap,
  illumination gain, sensor noise, reported-pose error) -> per-frame inverse
  projection into the mosaic canvas with feathered blending -> quality metrics
  (coverage, seam error, reprojection error, PSNR vs ground truth) and an
  analytic edge-compute budget model (fps / latency / memory per device tier).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- ground truth
def make_ground_truth(width=1024, height=768, seed=7, texture_sigma=9.0):
    """Procedural ortho scene: fields, roads, blocks, speckle texture."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.float64)
    # field parcels
    palette = np.array([[96, 140, 70], [120, 155, 80], [150, 140, 90],
                        [80, 120, 65], [170, 160, 110], [105, 130, 95]], float)
    cell = 128
    for y in range(0, height, cell):
        for x in range(0, width, cell):
            img[y:y + cell, x:x + cell] = palette[rng.integers(len(palette))]
    # roads (grid + diagonal)
    img[::192, :] = [60, 60, 62]
    img[:, ::256] = [60, 60, 62]
    for i in range(min(width, height)):
        j = int(i * height / width)
        img[max(0, j - 2):j + 3, i] = [70, 70, 72]
    # building blocks
    for _ in range(90):
        x, y = rng.integers(0, width - 40), rng.integers(0, height - 30)
        w, h = rng.integers(12, 42), rng.integers(10, 32)
        img[y:y + h, x:x + w] = rng.uniform(120, 210, 3)
    # fine texture so misregistration is measurable
    img += rng.normal(0, texture_sigma, img.shape)
    return np.clip(img, 0, 255)


# ---------------------------------------------------------------- flight stream
@dataclass
class Frame:
    image: np.ndarray            # HxWx3 float64, observed pixels
    true_cx: float               # true footprint centre on canvas (px)
    true_cy: float
    rep_cx: float                # reported (GNSS/IMU) centre, with error
    rep_cy: float
    heading_deg: float           # true heading offset from north-up
    rep_heading_deg: float
    gain: float


def make_height_map(width=1024, height=768, seed=7, crown_height_m=10.0,
                    n_crowns=260):
    """Canopy height field (metres): paraboloid crowns on flat ground.

    Crown radii 8-25 px (1.6-5.0 m at the real run's 0.2 m/px). Heights are
    max-composited. crown_height_m=0 returns flat ground. Separate RNG stream
    (seed offset) so the ground-truth texture is untouched.
    """
    rng = np.random.default_rng(seed + 100003)
    hmap = np.zeros((height, width), dtype=np.float64)
    if crown_height_m <= 0:
        return hmap
    yy, xx = np.mgrid[0:height, 0:width]
    for _ in range(n_crowns):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(8, 25)
        peak = crown_height_m * rng.uniform(0.6, 1.0)
        x0, x1 = max(0, int(cx - r)), min(width, int(cx + r) + 1)
        y0, y1 = max(0, int(cy - r)), min(height, int(cy + r) + 1)
        d2 = ((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2) / r ** 2
        crown = peak * np.clip(1.0 - d2, 0, None)
        hmap[y0:y1, x0:x1] = np.maximum(hmap[y0:y1, x0:x1], crown)
    return hmap


def flight_stream(gt, frame_w=320, frame_h=240, overlap=0.65, sidelap=0.45,
                  pose_sigma_px=1.5, heading_sigma_deg=0.4, seed=11,
                  gain_amp=0.08, noise_sigma=2.5, yaw_wobble_sigma_deg=1.2,
                  height_map=None, altitude_m=40.0):
    """Lawnmower survey; returns frames sampled by inverse-mapping the canvas."""
    rng = np.random.default_rng(seed)
    H, W = gt.shape[:2]
    step_x = frame_w * (1 - sidelap)
    step_y = frame_h * (1 - overlap)
    xs = np.arange(frame_w / 2, W - frame_w / 2 + 1, step_x)
    ys = np.arange(frame_h / 2, H - frame_h / 2 + 1, step_y)
    if xs[-1] < W - frame_w / 2:
        xs = np.append(xs, W - frame_w / 2)
    if ys[-1] < H - frame_h / 2:
        ys = np.append(ys, H - frame_h / 2)
    frames = []
    for row, cy in enumerate(ys):
        row_xs = xs if row % 2 == 0 else xs[::-1]
        for cx in row_xs:
            heading = float(rng.normal(0, 1.2)) * (yaw_wobble_sigma_deg / 1.2)  # yaw wobble
            img = _sample(gt, cx, cy, heading, frame_w, frame_h,
                          height_map=height_map, altitude_m=altitude_m)
            gain = 1.0 + (float(rng.uniform(0.92, 1.08)) - 1.0) * (gain_amp / 0.08)  # illumination drift
            img = np.clip(img * gain + rng.normal(0, 2.5, img.shape) * (noise_sigma / 2.5), 0, 255)
            frames.append(Frame(
                image=img, true_cx=float(cx), true_cy=float(cy),
                rep_cx=float(cx + rng.normal(0, pose_sigma_px)),
                rep_cy=float(cy + rng.normal(0, pose_sigma_px)),
                heading_deg=heading,
                rep_heading_deg=float(heading + rng.normal(0, heading_sigma_deg)),
                gain=gain))
    return frames


def _sample(gt, cx, cy, heading_deg, fw, fh, height_map=None, altitude_m=40.0):
    """Render a frame: canvas pixels seen through a rotated footprint.

    With a height_map, relief parallax is rendered: a point of height h at
    ground offset (dx, dy) from nadir appears at offset scaled by
    altitude/(altitude-h), so frame pixel (u, v) samples the ground at
    offset scaled by (1 - h/altitude), h read at the nominal ground point
    (first-order; no occlusion modelling). The mosaicker still assumes flat
    ground, which is exactly the error under test. Displacement at frame
    edge (160 px) for h=10 m, altitude=40 m is 40 px, independent of GSD.
    """
    th = math.radians(heading_deg)
    u, v = np.meshgrid(np.arange(fw) - fw / 2, np.arange(fh) - fh / 2)
    dx = u * math.cos(th) - v * math.sin(th)
    dy = u * math.sin(th) + v * math.cos(th)
    if height_map is not None:
        h = _bilinear(height_map[..., None], cx + dx, cy + dy)[..., 0]
        scale = 1.0 - np.clip(h, 0, altitude_m * 0.9) / altitude_m
        dx, dy = dx * scale, dy * scale
    return _bilinear(gt, cx + dx, cy + dy)


def _bilinear(img, x, y):
    H, W = img.shape[:2]
    x0 = np.clip(np.floor(x).astype(int), 0, W - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, H - 2)
    fx = np.clip(x - x0, 0, 1)[..., None]
    fy = np.clip(y - y0, 0, 1)[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


# ---------------------------------------------------------------- mosaicking
@dataclass
class Mosaic:
    width: int
    height: int
    accum: np.ndarray = field(init=False)
    weight: np.ndarray = field(init=False)
    seam_errors: list = field(default_factory=list)
    frame_latency_ms: list = field(default_factory=list)

    def __post_init__(self):
        self.accum = np.zeros((self.height, self.width, 3))
        self.weight = np.zeros((self.height, self.width))

    def add_frame(self, fr: Frame):
        """Inverse-project one frame by its reported pose; feather-blend."""
        t0 = time.perf_counter()
        fh, fw = fr.image.shape[:2]
        th = math.radians(fr.rep_heading_deg)
        # canvas bbox of the rotated footprint
        corners = np.array([[-fw/2, -fh/2], [fw/2, -fh/2], [fw/2, fh/2], [-fw/2, fh/2]])
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        pts = corners @ rot.T + [fr.rep_cx, fr.rep_cy]
        x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int), [self.width, self.height])
        if x1 <= x0 or y1 <= y0:
            return
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        dx, dy = gx - fr.rep_cx, gy - fr.rep_cy
        u = dx * math.cos(th) + dy * math.sin(th) + fw / 2
        v = -dx * math.sin(th) + dy * math.cos(th) + fh / 2
        inside = (u >= 0) & (u < fw - 1) & (v >= 0) & (v < fh - 1)
        if not inside.any():
            return
        warped = _bilinear(fr.image, np.clip(u, 0, fw - 1), np.clip(v, 0, fh - 1))
        # feather weight: ramp from footprint edge
        edge = np.minimum(np.minimum(u, fw - u), np.minimum(v, fh - v))
        w = np.clip(edge / 24.0, 0, 1) ** 2 * inside
        # seam error vs current mosaic on already-covered pixels
        cur_w = self.weight[y0:y1, x0:x1]
        covered = (cur_w > 0) & inside
        if covered.sum() > 200:
            cur = self.accum[y0:y1, x0:x1] / np.maximum(cur_w, 1e-9)[..., None]
            self.seam_errors.append(
                float(np.abs(warped - cur)[covered].mean()))
        self.accum[y0:y1, x0:x1] += warped * w[..., None]
        self.weight[y0:y1, x0:x1] += w
        self.frame_latency_ms.append((time.perf_counter() - t0) * 1000)

    def image(self):
        return self.accum / np.maximum(self.weight, 1e-9)[..., None]

    def coverage(self):
        return float((self.weight > 0).mean())


# ---------------------------------------------------------------- metrics
def evaluate(mosaic: Mosaic, gt, frames):
    img = mosaic.image()
    covered = mosaic.weight > 0
    mse = float(((img - gt) ** 2)[covered].mean())
    psnr = 10 * math.log10(255 ** 2 / mse) if mse > 0 else float("inf")
    reproj = [math.hypot(f.rep_cx - f.true_cx, f.rep_cy - f.true_cy) for f in frames]
    lat = np.array(mosaic.frame_latency_ms)
    return {
        "frames": len(frames),
        "coverage_pct": round(mosaic.coverage() * 100, 2),
        "psnr_db_covered": round(psnr, 2),
        "seam_mae_mean": round(float(np.mean(mosaic.seam_errors)), 3) if mosaic.seam_errors else None,
        "seam_mae_p95": round(float(np.percentile(mosaic.seam_errors, 95)), 3) if mosaic.seam_errors else None,
        "reprojection_err_px_mean": round(float(np.mean(reproj)), 3),
        "reprojection_err_px_p95": round(float(np.percentile(reproj, 95)), 3),
        "frame_latency_ms_mean": round(float(lat.mean()), 2),
        "frame_latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "throughput_fps_this_cpu": round(1000 / float(lat.mean()), 1),
    }


# ---------------------------------------------------------------- edge budget
# Analytic model only (labelled as estimates in the paper): per-frame cost is
# dominated by inverse projection + blending over the footprint bbox.
# ops_per_px ~ 60 flop (rotation, bilinear, feather, accumulate).
DEVICE_TIERS = {
    "Jetson Nano class (0.47 TFLOPS FP16, 4 GB)": (0.47e12, 25.6e9, 4),
    "Jetson Orin Nano class (20 TOPS, 8 GB)": (10e12, 68e9, 8),
    "Jetson Orin NX class (100 TOPS, 16 GB)": (50e12, 102.4e9, 16),
    "Raspberry Pi 5 class (CPU, 8 GB)": (0.05e12, 17e9, 8),
}

def edge_budget(frame_w=320, frame_h=240, canvas_w=1024, canvas_h=768,
                ops_per_px=60, bytes_per_px=40, efficiency=0.25,
                fixed_overhead_ms=1.5):
    """Analytic estimate. fixed_overhead covers decode/pose/kernel-launch;
    without it the model is meaningless at small frame sizes. Real deployments
    are usually bound by this overhead and by I/O, not by projection FLOPs."""
    px = frame_w * frame_h
    mosaic_mb = canvas_w * canvas_h * (3 * 8 + 8) / 1e6  # float64 accum+weight
    rows = {}
    for name, (flops, bw, ram_gb) in DEVICE_TIERS.items():
        t_compute = px * ops_per_px / (flops * efficiency)
        t_memory = px * bytes_per_px / bw
        t = max(t_compute, t_memory) + fixed_overhead_ms / 1000
        rows[name] = {
            "est_fps": round(1 / t, 1),
            "est_latency_ms_per_frame": round(t * 1000, 2),
            "mosaic_state_mb_float64": round(mosaic_mb, 1),
            "mosaic_state_mb_float32": round(mosaic_mb / 2, 1),
            "ram_gb": ram_gb,
        }
    return rows
