import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ortho_edge import (Mosaic, edge_budget, evaluate, flight_stream,
                        make_ground_truth, make_height_map)


def _run(pose_sigma=1.5, seed=11, **kw):
    gt = make_ground_truth(512, 384, seed=3)
    frames = flight_stream(gt, frame_w=192, frame_h=144, seed=seed,
                           pose_sigma_px=pose_sigma, **kw)
    m = Mosaic(gt.shape[1], gt.shape[0])
    for fr in frames:
        m.add_frame(fr)
    return gt, frames, m


def test_stream_has_overlap_and_frames():
    gt, frames, _ = _run()
    assert len(frames) >= 12
    assert all(f.image.shape == (144, 192, 3) for f in frames)


def test_coverage_high():
    _, _, m = _run()
    assert m.coverage() > 0.90


def test_perfect_pose_beats_noisy_pose():
    gt, f0, m0 = _run(pose_sigma=0.0)
    _, f1, m1 = _run(pose_sigma=3.0)
    assert evaluate(m0, gt, f0)["psnr_db_covered"] > evaluate(m1, gt, f1)["psnr_db_covered"]


def test_seam_error_finite_and_small():
    _, _, m = _run()
    assert m.seam_errors and max(m.seam_errors) < 40


def test_edge_budget_monotone():
    b = edge_budget()
    fps = [v["est_fps"] for v in b.values()]
    assert max(fps) > min(fps) > 0
    assert all(v["mosaic_state_mb_float32"] < v["ram_gb"] * 1000 for v in b.values())


def test_error_source_switches():
    # all error sources off -> only sub-pixel resampling floor remains
    # (small-canvas footprint centres are fractional; at reference size
    # they are integer and the ideal seam is exactly 0)
    _, _, m = _run(pose_sigma=0.0, heading_sigma_deg=0.0, gain_amp=0.0,
                   noise_sigma=0.0, yaw_wobble_sigma_deg=0.0)
    ideal = sum(m.seam_errors) / len(m.seam_errors)
    # photometric-only error leaves a clearly larger seam
    _, _, m2 = _run(pose_sigma=0.0, heading_sigma_deg=0.0)
    photo = sum(m2.seam_errors) / len(m2.seam_errors)
    assert photo > ideal + 1.0


def test_relief_parallax_adds_seam_error():
    # flat height map must be a no-op; dense 10 m crowns with every other
    # error source off must leave a clearly nonzero seam (parallax alone)
    gt = make_ground_truth(512, 384, seed=3)
    kw = dict(frame_w=192, frame_h=144, seed=11, pose_sigma_px=0.0,
              heading_sigma_deg=0.0, gain_amp=0.0, noise_sigma=0.0,
              yaw_wobble_sigma_deg=0.0)
    seams = {}
    for label, hmap in (("flat", make_height_map(512, 384, crown_height_m=0.0)),
                        ("crowns", make_height_map(512, 384, crown_height_m=10.0,
                                                   n_crowns=2000))):
        frames = flight_stream(gt, height_map=hmap, **kw)
        m = Mosaic(gt.shape[1], gt.shape[0])
        for fr in frames:
            m.add_frame(fr)
        seams[label] = sum(m.seam_errors) / len(m.seam_errors)
    assert seams["crowns"] > seams["flat"] + 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
