"""Dec 2 fixes: band identity after occlusion, IMU clock restarts, honest coverage, speed gate,
IMU health, 1.5 s window, lossless recording, web assets."""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Cameras"))

from band_labeler import BandLabeler                                # noqa: E402
from aibaseball.config import FusionConfig                               # noqa: E402
from aibaseball.data import clock_segments, map_device_clock             # noqa: E402
from aibaseball.markers import MarkerTrack                               # noqa: E402
from aibaseball.pipeline import _quality_gate                            # noqa: E402

S = [.2, .4, .7]
LABELS = ["pink_1", "pink_2", "pink_3"]


def _upright_then_lost(labeler):
    knob, up = np.array([0, 1.0, 3.0]), np.array([0, -1.0, 0])
    for i in range(10):
        labeler.label(i / 120, [knob + up * s for s in S])
    return knob, 10 / 120


def test_two_band_reacquisition_mid_swing_is_rejected_not_flipped():
    lab = BandLabeler(LABELS, S, [0, 1, 0])
    knob, t = _upright_then_lost(lab)
    down = np.array([.3, .95, 0]) / np.linalg.norm([.3, .95, 0])
    assert lab.label(t + .2, [knob + down * s for s in S[:2]]) == {}
    assert lab.rejected == 1
    named = lab.label(t + .21, [knob + down * s for s in S])        # 3 unequal gaps: direction known
    assert np.linalg.norm(named["pink_1"] - (knob + down * .2)) < 1e-9


def test_new_stance_after_long_absence_may_use_gravity():
    lab = BandLabeler(LABELS, S, [0, 1, 0])
    knob, t = _upright_then_lost(lab)
    up = np.array([0, -1.0, 0])
    named = lab.label(t + 2.0, [knob + up * s for s in S[:2]])
    assert set(named) == {"pink_1", "pink_2"}


def test_imu_restart_is_mapped_per_clock_segment():
    t = np.arange(0, 2, .0025)
    host = (1000 + t + .004 + np.random.default_rng(1).random(len(t)) * .003) * 1e9
    tx = np.where(t < 1, 5_000_000 + t * 1e6, (t - 1) * 1e6).astype(np.int64)
    assert len(clock_segments(tx, host)) == 2
    m = map_device_clock(tx, host)
    assert np.all(np.diff(m) > 0)
    assert np.max(np.abs(m - (1000 + t + .004))) < .002


def test_genuine_32bit_wrap_is_not_a_restart():
    t = np.arange(0, 1, .0025)
    tx = ((2 ** 32 - 300_000 + t * 1e6) % 2 ** 32).astype(np.int64)
    host = (50 + t) * 1e9
    assert len(clock_segments(tx, host)) == 1
    assert np.allclose(map_device_clock(tx, host), 50 + t, atol=1e-6)


def test_marker_coverage_counts_frames_missing_from_jsonl():
    t_cam = np.array([0.0, 1.0])                         # JSONL rows 1 s apart: frames between are missing
    tr = MarkerTrack("pink_1", .2, np.zeros((2, 3)), np.zeros((2, 3)), np.array([True, True]),
                     np.zeros((2, 3)), np.zeros(2))
    s = tr.summary(t_cam, (0.0, 1.0), fps=120)
    assert s["seen_pct"] < 2 and s["longest_gap_ms"] > 950


def test_speed_withheld_with_reason_when_fusion_checks_fail():
    cfg = FusionConfig()
    m = types.SimpleNamespace(speed_reliable=True, speed_note="", bat_speed_mph=70.0,
                              peak_bat_speed_mph=72.0, peak_hand_speed_mph=20.0)
    _quality_gate(m, cfg, 0.2, 20.0, {"pink_1": {"residual_rms_mm": 80.0}})
    assert not m.speed_reliable and np.isnan(m.bat_speed_mph)
    assert "timing match" in m.speed_note and "bat axis" in m.speed_note and "residual" in m.speed_note
    ok = types.SimpleNamespace(speed_reliable=True, speed_note="", bat_speed_mph=70.0,
                               peak_bat_speed_mph=72.0, peak_hand_speed_mph=20.0)
    _quality_gate(ok, cfg, 0.9, 2.0, {"pink_1": {"residual_rms_mm": 10.0}})
    assert ok.speed_reliable and ok.bat_speed_mph == 70.0


def test_capture_window_is_one_and_a_half_seconds_each_side():
    sw = FusionConfig().swing
    assert (sw.capture_pre_s, sw.capture_post_s) == (1.5, 1.5)
    assert (sw.ring_pre_frames, sw.ring_post_frames) == (600, 600)


def test_imu_health_reports_missing_slow_and_ok(tmp_path):
    from app.imu_health import ImuHealth
    h = ImuHealth(400, str(tmp_path / "imu.log"))
    assert h.snapshot()["state"] == "none"
    (tmp_path / "imu.log").write_text("1200 samples  398.2 Hz  resyncs=0 skipped=0B\n")
    for i in range(1000):
        h.update(i * .0025 + (.05 if i > 500 else 0), [0, 0, 0], [0, 0, 9.8])
    snap = h.snapshot()
    assert snap["state"] == "ok" and snap["gaps_over_10ms"] == 1 and "resyncs=0" in snap["parser"]
    h.update(0.0)
    assert h.snapshot()["clock_restarts"] == 1


def test_recording_defaults_to_lossless_first():
    from config import CameraConfig
    assert CameraConfig().record_codec == "auto"
    src = open(os.path.join(os.path.dirname(__file__), "..", "Cameras", "zed_camera.py")).read()
    assert 'AUTO_CODECS = ("h265-lossless", "lossless-cpu", "h265")' in src   # pyzed absent in CI


def test_static_assets_and_pages_are_served(tmp_path, monkeypatch):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    import app.backend as be
    import app.server as sv
    monkeypatch.setattr(be, "SWINGS", str(tmp_path))
    monkeypatch.setattr(sv, "SWINGS", str(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), sv.make_handler(be.Backend(), restart=lambda: None))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % httpd.server_address[1]
    try:
        with urllib.request.urlopen(base + "/static/app.css") as r:
            assert r.headers["Content-Type"].startswith("text/css")
        with urllib.request.urlopen(base + "/static/fonts/barlow-latin-400-normal.woff2") as r:
            assert r.headers["Content-Type"] == "font/woff2"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/static/../server.py")
        page = sv.swing_page({"id": "x", "files": ["replay.json"],
                              "swing": {"metrics": {"contact_detected": False, "peak_bat_speed_mph": 61.0}}})
        assert "Peak barrel speed" in page and "Dry swing" in page and "Sweet spot at contact" not in page
    finally:
        httpd.shutdown()


def test_follow_through_noise_is_cut_from_the_display():
    from aibaseball.replay_fill import camera_guided_replay, display_end
    from aibaseball.trajectory import Trajectory
    t = np.arange(0, 1.0, .0025)
    p = np.column_stack([t, 0 * t, 0 * t])
    tr = Trajectory(t, p, np.tile([1., 0, 0], (len(t), 1)), np.tile([0, 1., 0], (len(t), 1)),
                    np.zeros((len(t), 3)), np.ones(len(t), bool))
    tc = np.arange(0, .55, 1 / 120)                      # camera loses the bat at 0.55 s (follow-through)
    rp = camera_guided_replay(tr, tc, np.column_stack([tc, 0 * tc, 0 * tc]), np.tile([0, 1., 0], (len(tc), 1)))
    end = display_end(rp, t_ref=.4, t_end=.95, sweet_s=.6)
    assert .54 <= end <= .7
    assert display_end(rp, t_ref=.1, t_end=.95, sweet_s=.6) == pytest.approx(.4)   # capped 0.3 s after contact


# ---------------------------------------------------------------- Dec 3: real-swing fixes
def _cam_from_dirs(t, dirs, s=(.30, .46, .64)):
    from aibaseball.data import CameraData
    knob = np.array([0.4, -0.2, 2.2])
    pts = {f"pink_{i + 1}": np.array([knob + si * d for d in dirs]) for i, si in enumerate(s)}
    return CameraData(np.asarray(t, float), pts, np.array([0, 9.8, 0]), {})


def test_reversed_blip_and_stuck_reversal_are_fixed():
    from aibaseball.quality import fix_band_reversals
    t = np.arange(0, 1, 1 / 120)
    ang = 2.0 * t                                        # slow, smooth rotation
    dirs = np.column_stack([np.sin(ang), -np.cos(ang), 0 * t])
    raw = dirs.copy()
    raw[40:44] *= -1                                     # short reversed blip
    raw[90:] *= -1                                       # labeler flips and stays flipped
    cam, n = fix_band_reversals(_cam_from_dirs(t, raw), {"pink_1": .30, "pink_2": .46, "pink_3": .64})
    got = cam.points["pink_3"] - cam.points["pink_1"]
    got /= np.linalg.norm(got, axis=1, keepdims=True)
    assert n == 4 + 30 and np.all(np.sum(got * dirs, 1) > .99)


def test_fast_swing_through_occlusion_is_not_flipped():
    from aibaseball.quality import fix_band_reversals
    t = np.arange(0, .5, 1 / 120)
    ang = 40.0 * t                                       # 40 rad/s swing
    dirs = np.column_stack([np.sin(ang), -np.cos(ang), 0 * t])
    keep = ~((t > .2) & (t < .27))                       # 70 ms occlusion: bat turns ~160 degrees
    cam, n = fix_band_reversals(_cam_from_dirs(t[keep], dirs[keep]), {"pink_1": .30, "pink_2": .46, "pink_3": .64})
    assert n == 0


def test_bat_line_lowpass_removes_jitter_and_keeps_gaps_empty():
    from aibaseball.quality import lowpass_bat_line
    rng = np.random.default_rng(0)
    t = np.arange(0, 1, 1 / 120)
    axis = np.column_stack([np.sin(t), -np.cos(t), 0 * t]) + rng.normal(0, .05, (len(t), 3))
    knob = np.column_stack([t, 0 * t, 2 + 0 * t]) + rng.normal(0, .01, (len(t), 3))
    axis[50:60] = np.nan; knob[50:60] = np.nan
    k, u = lowpass_bat_line(t, knob, axis, 15)
    assert np.isnan(u[50:60]).all() and np.isnan(k[50:60]).all()
    rate = lambda a: np.nanmax(np.linalg.norm(np.diff(a, axis=0), axis=1)) * 120
    assert rate(u) < .5 * rate(axis / np.linalg.norm(axis, axis=1, keepdims=True))


def test_knob_filter_snaps_back_instead_of_diverging():
    from aibaseball.trajectory import kalman_knob
    t = np.arange(0, 1, .0025)
    acc = np.tile([0, 0, 20.0], (len(t), 1))             # badly wrong IMU acceleration (2 g leftover)
    tc = np.arange(0, 1, 1 / 120)
    pc = np.column_stack([tc, 0 * tc, 2 + 0 * tc])
    pos, _ = kalman_knob(t, acc, tc, pc)
    err = np.linalg.norm(pos - np.column_stack([t, 0 * t, 2 + 0 * t]), axis=1)
    assert err.max() < .3


def test_camera_quaternion_survives_a_reversed_frame():
    from aibaseball.cam_orientation import camera_orientation
    t = np.arange(0, .6, 1 / 120)
    ang = 20 * t
    true = np.column_stack([np.cos(ang), np.sin(ang), 0 * t])
    u = true.copy()
    u[30] *= -1                                          # one band-flipped frame
    co = camera_orientation(t, u)
    assert np.linalg.norm(co.omega, axis=1).max() < 22  # no rate spike (true rate 20 rad/s)
    assert np.all(np.sum(co.axis * true, 1) > .999)
    assert np.all(np.sum(co.q[1:] * co.q[:-1], 1) > 0)  # sign-continuous quaternions


def test_hemisphere_continuity_across_nan_gap():
    from aibaseball import quat as Q
    q = np.array([[1, 0, 0, 0], [np.nan] * 4, [-0.99, -0.1, 0, 0]], float)
    out = Q.hemisphere_continuous(q)
    assert out[2, 0] > 0 and np.isnan(out[1]).all()
