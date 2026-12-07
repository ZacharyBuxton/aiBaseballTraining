"""Dec 7: contact speed always on the Swings tab; Good/Review tracking from camera coverage (40%)."""
import json
import types

import numpy as np


def test_contact_speed_is_kept_when_the_speed_gate_withholds_it(tmp_path):
    from aibaseball.config import FusionConfig
    from aibaseball.data import load_camera_jsonl, load_imu_csv
    from aibaseball.pipeline import process_swing
    from aibaseball.simulate import SimParams, simulate, write_session
    paths = write_session(simulate(SimParams(seed=7)), str(tmp_path))
    cam, imu = load_camera_jsonl(paths["camera"]), load_imu_csv(paths["imu"])
    ok = process_swing(cam, imu, FusionConfig()).metrics
    assert ok.speed_reliable and ok.bat_speed_ungated_mph == ok.bat_speed_mph
    cfg = FusionConfig()
    cfg.swing.min_sync_corr = 1.01                    # force the speed checks to fail
    m = process_swing(cam, imu, cfg).metrics.to_dict()
    assert not m["speed_reliable"] and m["bat_speed_mph"] is None
    assert abs(m["bat_speed_ungated_mph"] - ok.bat_speed_mph) < 0.01


def test_quality_gate_leaves_the_ungated_contact_speed_alone():
    from aibaseball.config import FusionConfig
    from aibaseball.pipeline import _quality_gate
    m = types.SimpleNamespace(speed_reliable=True, speed_note="", bat_speed_mph=70.0,
                              peak_bat_speed_mph=72.0, peak_hand_speed_mph=20.0,
                              bat_speed_ungated_mph=70.0)
    _quality_gate(m, FusionConfig(), 0.2, 2.0, {})
    assert np.isnan(m.bat_speed_mph) and m.bat_speed_ungated_mph == 70.0


def _swing(root, sid, status, coverage, metrics):
    d = root / sid
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"created": sid, "source": "test", "status": status}))
    (d / "swing.json").write_text(json.dumps({"metrics": metrics,
                                              "diagnostics": {"camera_coverage": coverage}}))


def test_tracking_label_follows_camera_coverage_and_rows_get_contact_speed(tmp_path, monkeypatch):
    import app.backend as be
    from app.server import swing_page
    monkeypatch.setattr(be, "SWINGS", str(tmp_path))
    # Old statuses on purpose: the label now comes from coverage, not the stored speed check
    _swing(tmp_path, "a_high", "saved; review tracking quality", 0.45,
           {"bat_speed_mph": None, "bat_speed_ungated_mph": 68.2, "speed_reliable": False})
    _swing(tmp_path, "b_edge", "saved; review tracking quality", 0.40,
           {"bat_speed_mph": None, "bat_speed_ungated_mph": 66.0})
    _swing(tmp_path, "c_low", "ok", 0.30, {"bat_speed_mph": 61.0})      # older swing.json: no ungated key
    b = be.Backend()
    rows = {r["id"]: r for r in b.list_swings()}
    assert rows["a_high"]["tracking_good"] is True and rows["b_edge"]["tracking_good"] is True
    assert rows["c_low"]["tracking_good"] is False
    assert rows["a_high"]["bat_speed_ungated_mph"] == 68.2 and rows["c_low"]["bat_speed_ungated_mph"] == 61.0
    assert 'class="tag ok">Good tracking' in swing_page(b.swing_detail("a_high"))
    assert 'class="tag warn">Review tracking' in swing_page(b.swing_detail("c_low"))
    assert b.cfg.swing.good_tracking_coverage == 0.40
