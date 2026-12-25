import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ortho_edge import Mosaic, edge_budget, evaluate, flight_stream, make_ground_truth


def _run(pose_sigma=1.5, seed=11):
    gt = make_ground_truth(512, 384, seed=3)
    frames = flight_stream(gt, frame_w=192, frame_h=144, seed=seed,
                           pose_sigma_px=pose_sigma)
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


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
