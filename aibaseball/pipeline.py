"""
pipeline.py -- one function from raw recordings to metrics: process_swing().

    camera JSONL + IMU CSV  ->  bat line  ->  swing detect  ->  time sync  ->  self-calibration
                            ->  quaternion MEKF  ->  trajectory  ->  metrics  ->  coaching
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import quat as Q
from .calib import Calibration, calibrate
from .coaching import RuleBasedCoach
from .config import FusionConfig, G
from .data import CameraData, ImuData, bat_line_from_markers
from .ekf import EkfResult, run_ekf
from .cam_orientation import CamOrientation, camera_angles, camera_orientation, compare_with_imu
from .markers import MarkerFill, fill_markers, write_outputs as write_marker_outputs
from .metrics import BLAST_REFERENCE, SwingMetrics, compute_metrics
from .quality import clean_camera, fix_band_reversals, lowpass_bat_line, lowpass_signal, optical_support
from .replay_fill import ReplayFill, camera_guided_replay, display_end
from .swing import Swing, detect_swings, detect_swings_imu
from .sync import axis_rate, estimate_offset
from .trajectory import Trajectory, build_trajectory


class NoSwingError(RuntimeError):
    pass


def merge_accels(accel, accel_hg, cfg: FusionConfig):
    """
    The ICM45686 accelerometer clips at +-32 g, and the wrist exceeds that late in the swing --
    exactly where the camera tends to lose the markers. The board's ADXL375 reads to +-200 g, so
    where the ICM is saturated its samples are swapped in (noisier, but not clipped).
    Returns (accel, valid): valid is False only where neither sensor is usable.
    """
    sat = np.any(np.abs(accel) >= 0.95 * cfg.imu.accel_saturation_ms2, axis=1)
    out = accel.copy()
    valid = ~sat
    if cfg.imu.use_highg_when_saturated and accel_hg is not None and np.any(accel_hg):
        hg_ok = sat & np.all(np.abs(accel_hg) < 0.95 * cfg.imu.hg_saturation_ms2, axis=1)
        out[hg_ok] = accel_hg[hg_ok]
        valid = valid | hg_ok
    return out, valid


@dataclass
class SwingResult:
    swing: Swing
    metrics: SwingMetrics
    notes: List[str]
    traj: Trajectory
    ekf: EkfResult
    calib: Calibration
    up: np.ndarray
    time_offset_s: float
    sync_corr: float
    camera_coverage: float           # fraction of camera frames in the swing with a bat line
    timings_ms: dict = field(default_factory=dict)
    cam_t: Optional[np.ndarray] = None
    cam_knob: Optional[np.ndarray] = None
    cam_axis: Optional[np.ndarray] = None
    markers: Optional[MarkerFill] = None
    cam_orient: Optional[CamOrientation] = None
    cam_vs_imu: dict = field(default_factory=dict)
    camera_rejected: int = 0
    replay: Optional[ReplayFill] = None
    imu_gaps: int = 0
    band_flips: int = 0

    def diagnostics(self) -> dict:
        e = self.ekf
        active = (self.traj.t >= self.swing.t_onset) & (self.traj.t <= self.swing.t_end)
        return {
            "time_offset_ms": round(self.time_offset_s * 1e3, 2),
            "sync_correlation": round(self.sync_corr, 3),
            "camera_coverage": round(self.camera_coverage, 3),
            "camera_frames_rejected": self.camera_rejected,
            "imu_gaps_over_10ms": self.imu_gaps,
            "camera_band_flips_fixed": self.band_flips,
            "replay": ({
                "estimated_samples": int(self.replay.estimated.sum()),
                "total_samples": len(self.replay.traj.t),
                "active_swing_estimated_fraction": _active_fraction(self.replay.estimated,
                                                                    self.replay.traj.t, self.swing),
                "active_swing_hidden_fraction": _active_fraction(self.replay.hidden,
                                                                 self.replay.traj.t, self.swing),
                "max_distance_to_camera_support_s": round(float(self.replay.nearest_support_s.max()), 4),
                "method": "camera-anchored replay; IMU/model estimates in optical gaps; metrics remain separate",
            } if self.replay is not None else None),
            "camera_quaternion_vs_imu": self.cam_vs_imu,
            "swing_end_s": self.swing.t_end,
            "speed_reliable": self.metrics.speed_reliable,
            "speed_note": self.metrics.speed_note,
            "calib_rms_axis_deg": round(self.calib.rms_axis_deg, 2),
            "calib_rms_gravity_deg": (None if np.isnan(self.calib.rms_gravity_deg)
                                      else round(self.calib.rms_gravity_deg, 2)),
            "grip_axis_imu": np.round(self.calib.grip_axis, 4).tolist(),
            "gyro_bias_rads": np.round(e.bias[-1], 5).tolist(),
            "ekf_camera_updates": e.n_cam_updates,
            "ekf_camera_rejected": e.n_cam_rejected,
            "ekf_gravity_updates": e.n_grav_updates,
            "ekf_median_innovation_deg": (round(float(np.median(e.cam_innov_deg)), 2)
                                          if len(e.cam_innov_deg) else None),
            "ekf_smoothed": bool(e.smoothed),
            "markers": (self.markers.summary((self.swing.t_onset, self.swing.t_end))
                        if self.markers is not None else None),
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
        }

    def save(self, out_dir: str, bat_cfg) -> dict:
        os.makedirs(out_dir, exist_ok=True)
        summary = {"metrics": self.metrics.to_dict(), "coaching": self.notes,
                   "blast_reference": BLAST_REFERENCE,
                   "diagnostics": self.diagnostics()}
        with open(os.path.join(out_dir, "swing.json"), "w") as f:
            json.dump(summary, f, indent=2)
        tr = self.traj
        ss = tr.point(bat_cfg.sweet_spot_s_m)
        tip = tr.point(bat_cfg.length_m)
        spd = tr.speed(bat_cfg.sweet_spot_s_m)
        with open(os.path.join(out_dir, "fused.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "qw", "qx", "qy", "qz", "knob_x", "knob_y", "knob_z",
                        "axis_x", "axis_y", "axis_z", "tip_x", "tip_y", "tip_z",
                        "sweet_x", "sweet_y", "sweet_z", "sweet_speed_mps", "att_std_deg",
                        "speed_valid", "in_swing"])
            t0 = self.swing.t_onset
            for k in range(len(tr.t)):
                w.writerow([round(tr.t[k] - t0, 6), *np.round(self.ekf.q[k], 6),
                            *np.round(tr.knob[k], 5), *np.round(tr.axis[k], 5),
                            *np.round(tip[k], 5), *np.round(ss[k], 5), round(float(spd[k]), 4),
                            round(float(self.ekf.att_std_deg[k]), 3),
                            int(tr.valid[k]) if tr.valid is not None else 1,
                            int(self.swing.t_onset <= tr.t[k] <= self.swing.t_end)])
        if self.markers is not None:
            write_marker_outputs(self.markers, out_dir, self.swing.t_onset)
        if self.cam_orient is not None:
            co = self.cam_orient
            with open(os.path.join(out_dir, "camera_orientation.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t_s", "qw", "qx", "qy", "qz", "omega_x", "omega_y", "omega_z",
                            "omega_mag_rads", "axis_x", "axis_y", "axis_z"])
                for k in range(len(co.t)):
                    w.writerow([round(co.t[k] - self.swing.t_onset, 6), *np.round(co.q[k], 6),
                                *np.round(co.omega[k], 4),
                                round(float(np.linalg.norm(co.omega[k])), 4), *np.round(co.axis[k], 5)])
        self.save_replay(out_dir, bat_cfg)
        return summary

    @property
    def display_end(self):
        """End of the shown swing: detected end, or earlier where follow-through tracking breaks down."""
        e = getattr(self.replay, "t_end_display", None) if self.replay is not None else None
        return self.swing.t_end if e is None else min(self.swing.t_end, e)

    def save_replay(self, out_dir, bat_cfg):
        """Same camera-led pose stream for the browser, PNG and downloadable CSV."""
        if self.replay is None:
            return
        rp, sw = self.replay, self.swing
        tr = rp.traj
        ms = self.traj.speed(bat_cfg.sweet_spot_s_m)          # metric track, interpolated to display
        ok = np.isfinite(ms)
        speed = (np.interp(tr.t, self.traj.t[ok], ms[ok]) if ok.sum() > 1
                 else np.full(len(tr.t), np.nan))
        mv = (self.traj.valid if self.traj.valid is not None else np.ones(len(self.traj.t), bool))
        valid = np.interp(tr.t, self.traj.t, (mv & ok).astype(float)) >= .999
        valid &= ~rp.estimated
        conf = rp.confidence if rp.confidence is not None else (~rp.estimated).astype(float)
        frames = []
        with open(os.path.join(out_dir, 'replay.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_s', 'knob_x', 'knob_y', 'knob_z', 'axis_x', 'axis_y', 'axis_z',
                        'pose_source', 'speed_valid', 'in_swing', 'distance_to_camera_s', 'accel_used'])
            for i, time_s in enumerate(tr.t):
                active = sw.t_onset <= time_s <= sw.t_end
                source = 'imu_estimate' if rp.estimated[i] else 'camera_supported'
                w.writerow([round(float(time_s-sw.t_onset), 6), *tr.knob[i], *tr.axis[i], source,
                            int(valid[i]), int(active), round(float(rp.nearest_support_s[i]), 6),
                            int(rp.accel_used[i])])
                if sw.t_onset-.1 <= time_s <= self.display_end:
                    if not np.isfinite(tr.knob[i]).all() or not np.isfinite(tr.axis[i]).all():
                        continue
                    frames.append({
                        't': round(float(time_s-sw.t_onset), 6),
                        'knob': np.round(tr.knob[i], 5).tolist(),
                        'axis': np.round(tr.axis[i], 6).tolist(),
                        'source': source,
                        'speed': round(float(speed[i]*2.236936292), 2)
                                 if valid[i] and active and np.isfinite(speed[i]) else None,
                        'distance_to_camera_ms': round(float(rp.nearest_support_s[i]*1000), 1),
                        'confidence': round(float(conf[i]), 3),
                    })
        with open(os.path.join(out_dir, 'replay.json'), 'w') as f:
            json.dump({'length_m': bat_cfg.length_m, 'sweet_spot_s_m': bat_cfg.sweet_spot_s_m,
                       'marker_s_m': bat_cfg.marker_s_m,
                       'up': np.asarray(self.up).tolist(), 'frames': frames,
                       't_contact': (round(float(self.metrics.t_contact - sw.t_onset), 4)
                                     if np.isfinite(self.metrics.t_contact) else None),
                       'contact_detected': bool(self.metrics.contact_detected),
                       't_end': round(float(self.display_end - sw.t_onset), 4),
                       'note': 'Pink: camera-supported pose. Orange: IMU/model estimate, not a camera measurement.'},
                      f, allow_nan=False)


def _active_fraction(mask, t, sw):
    if mask is None:
        return None
    a = (t >= sw.t_onset) & (t <= sw.t_end)
    return float(np.asarray(mask)[a].mean()) if a.any() else None


def _quality_gate(metrics, cfg, sync_corr, calib_rms_deg, marker_summary) -> None:
    """Withhold speed when sync, calibration or band agreement fail, and say which failed."""
    sw = cfg.swing
    failed = []
    if sync_corr is not None and not sync_corr >= sw.min_sync_corr:
        failed.append(f"camera/IMU timing match {sync_corr:.2f} < {sw.min_sync_corr:g}")
    if not calib_rms_deg <= sw.max_calib_rms_deg:
        failed.append(f"IMU vs camera bat axis {calib_rms_deg:.1f} deg > {sw.max_calib_rms_deg:g} deg")
    res = [v["residual_rms_mm"] for v in (marker_summary or {}).values()
           if v.get("residual_rms_mm") is not None]
    if res and not float(np.median(res)) <= sw.max_marker_residual_mm:
        failed.append(f"band residual {float(np.median(res)):.0f} mm > {sw.max_marker_residual_mm:g} mm")
    metrics.quality_checks = {"sync_corr": sync_corr, "calib_rms_deg": calib_rms_deg,
                              "marker_residual_mm": float(np.median(res)) if res else None,
                              "failed": failed}
    if failed:
        metrics.speed_reliable = False
        metrics.bat_speed_mph = metrics.peak_bat_speed_mph = metrics.peak_hand_speed_mph = float("nan")
        metrics.speed_note = ("Speed withheld: " + "; ".join(failed) + ". "
                              + (metrics.speed_note or "")).strip()


def process_swing(cam: CameraData, imu: ImuData, cfg: FusionConfig = FusionConfig(),
                  swing_index: int = -1, coach=None, verbose: bool = False,
                  t_trigger: Optional[float] = None) -> SwingResult:
    tm = {}
    t_start = time.perf_counter()

    cam, rejected = clean_camera(cam, cfg.bat.marker_s_m)
    g = cam.gravity_cam if cam.gravity_cam is not None else np.asarray(cfg.gravity_cam, float)
    up = -np.asarray(g, float) / np.linalg.norm(g)
    # near-equal band gaps let the knob end flip mid-swing; then smooth tremor/stereo jitter
    cam, band_flips = fix_band_reversals(cam, cfg.bat.marker_s_m, up)
    knob_c, axis_c, count = bat_line_from_markers(cam, cfg.bat)
    knob_c, axis_c = lowpass_bat_line(cam.t, knob_c, axis_c, cfg.camera_lowpass_hz)
    tm["bat_line"] = (time.perf_counter() - t_start) * 1e3

    swings = detect_swings_imu(imu, cfg)
    if not swings:
        raise NoSwingError(f"No swing found in the IMU data (trigger {cfg.swing.trigger_source}; "
                           f"peak |omega| {np.linalg.norm(imu.gyro, axis=1).max():.1f} rad/s, peak "
                           f"| |a|-g | {np.abs(np.linalg.norm(imu.accel, axis=1) - 9.80665).max():.1f} "
                           f"m/s^2). Tune with: python -m aibaseball.trigger_tune --csv <imu.csv>")
    if t_trigger is not None:
        # ring-buffer window: analyse the swing that contains (or is nearest) the trigger frame
        sw = min(swings, key=lambda s: 0.0 if s.t_onset - 0.05 <= t_trigger <= s.t_end
                 else min(abs(s.t_onset - t_trigger), abs(s.t_end - t_trigger)))
    else:
        sw = swings[swing_index]

    # ---- time sync
    t1 = time.perf_counter()
    offset, corr = cfg.sync.fixed_offset_s, 0.0
    if cfg.sync.use_xcorr:
        imu_rate = lowpass_signal(imu.t, np.linalg.norm(imu.gyro, axis=1), cfg.camera_lowpass_hz)
        if imu.has_host_clock:
            sync_camera = (cam.t >= sw.t_onset - .3 - cfg.sync.max_offset_s) & (cam.t <= sw.t_end)
            cam_rate = axis_rate(cam.t[sync_camera], axis_c[sync_camera])
            win = (sw.t_onset - 0.3, sw.t_end)
            offset, corr = estimate_offset(cam.t[sync_camera], cam_rate, imu.t, imu_rate,
                                           cfg.sync.max_offset_s, window=win)
        else:
            cam_rate = axis_rate(cam.t, axis_c)
            # Legacy CSV: IMU time starts at 0, so search the whole camera span.
            span = (cam.t[-1] - cam.t[0]) + (imu.t[-1] - imu.t[0])
            imu0 = imu.shifted(cam.t[0] - imu.t[0])
            off2, corr = estimate_offset(cam.t, cam_rate, imu0.t, imu_rate, span)
            offset = (cam.t[0] - imu.t[0]) + off2
    imu = imu.shifted(offset)
    sw = Swing(sw.t_onset + offset, sw.t_peak + offset, sw.t_end + offset,
               None if sw.t_contact is None else sw.t_contact + offset, sw.peak_rads)
    tm["sync"] = (time.perf_counter() - t1) * 1e3

    # ---- window
    # Keep stance for calibration, but STOP fusion/smoothing at swing end. Later held-bat
    # observations must not pull the RTS solution or inflate the dry-swing speed peak.
    w0, w1 = sw.t_onset - cfg.swing.pre_roll_s, sw.t_end
    win_imu = imu.slice(w0, w1)
    cm = (cam.t >= w0) & (cam.t <= w1)
    t_cam, knob_w, axis_w = cam.t[cm], knob_c[cm], axis_c[cm]
    in_swing = (cam.t >= sw.t_onset) & (cam.t <= sw.t_end)
    # JSONL contains only published frames; its row count alone can report 100% despite
    # a long complete dropout. Include absent frame slots in the denominator.
    fps = float(cam.meta.get("camera", {}).get("fps", 0) or 0)
    if fps <= 0 and len(cam.t)>1:
        fps = 1.0/float(np.median(np.diff(cam.t)))
    expected = max(1, int(round((sw.t_end-sw.t_onset)*fps))+1)
    coverage = min(1.0, float(np.isfinite(axis_c[in_swing]).all(axis=1).sum())/expected)

    # ---- calibration + EKF
    t1 = time.perf_counter()
    t_axis_end = sw.t_contact if sw.t_contact is not None else sw.t_peak
    cal = calibrate(win_imu.t, win_imu.gyro, win_imu.accel, t_cam, axis_w, up, t_axis_end, cfg.ekf,
                    cfg.sync.refine_max_s)
    if cal.dt_refine:
        d = cal.dt_refine
        offset += d
        win_imu = win_imu.shifted(d)
        cal.t_ref += d
        sw = Swing(sw.t_onset + d, sw.t_peak + d, sw.t_end + d,
                   None if sw.t_contact is None else sw.t_contact + d, sw.peak_rads)
        # Refinement shifts IMU times; still exclude all later optical observations.
        keep = t_cam <= sw.t_end
        t_cam, knob_w, axis_w = t_cam[keep], knob_w[keep], axis_w[keep]
        cm &= cam.t <= sw.t_end
    tm["calibration"] = (time.perf_counter() - t1) * 1e3
    t1 = time.perf_counter()
    ekf = run_ekf(win_imu.t, win_imu.gyro, win_imu.accel, t_cam, axis_w, up, cal, cfg.ekf,
                  cfg.imu.gyro_saturation_rads, smooth=cfg.ekf.smooth)
    tm["ekf"] = (time.perf_counter() - t1) * 1e3

    # ---- trajectory, metrics, coaching
    t1 = time.perf_counter()
    acc_world = acc_valid = None
    imu_gap = np.r_[False, np.diff(win_imu.t) > .01]
    if cfg.knob_track == "kalman":
        acc_body, acc_valid = merge_accels(win_imu.accel,
                                           win_imu.accel_hg if cfg.imu.use_adxl375 else None, cfg)
        acc_world = Q.rotate(ekf.q, acc_body) + np.asarray(g, float)
        acc_valid &= ~imu_gap
        # lever arm: the IMU sits imu_s_m up the handle from the knob, so remove the
        # tangential + centripetal terms to get the knob's acceleration
        r_arm = cfg.bat.imu_s_m * ekf.axis
        w = ekf.omega_world
        alpha = np.gradient(w, ekf.t, axis=0)
        acc_world = acc_world - np.cross(alpha, r_arm) - np.cross(w, np.cross(w, r_arm))
        # Leftover gravity / bias: in the still stance the true acceleration is ~0, so whatever
        # remains is calibration error. Removing it stops the double integration drifting.
        still = (np.linalg.norm(win_imu.gyro, axis=1) < 1.0) & (win_imu.t < sw.t_onset) & acc_valid
        if still.sum() > 50:
            acc_world = acc_world - np.median(acc_world[still], axis=0)
        if sw.t_contact is not None:      # impact ringing: don't integrate it
            acc_valid &= ~((win_imu.t >= sw.t_contact - 0.005) & (win_imu.t <= sw.t_contact + 0.05))
    traj = build_trajectory(ekf.t, ekf.axis, ekf.omega_world, t_cam, knob_w,
                            lam=cfg.knob_spline_lam, acc_world=acc_world, axis_cam=axis_w,
                            flex_lam=cfg.flex_lam, acc_valid=acc_valid,
                            marker_pts={m: p[cm] for m, p in cam.points.items()},
                            marker_s=cfg.bat.marker_s_m, max_gap_s=cfg.swing.max_camera_gap_s)
    traj.valid = optical_support(traj.t, t_cam[np.isfinite(axis_w).all(axis=1)],
                                 cfg.swing.max_camera_gap_s, cfg.swing.reacquire_guard_s)
    # A display estimate is allowed through a gap; a speed claim is not.
    for i in np.flatnonzero(imu_gap):
        guard = cfg.swing.reacquire_guard_s
        traj.valid[(traj.t >= win_imu.t[i-1]-guard) & (traj.t <= win_imu.t[i]+guard)] = False
    metrics = compute_metrics(traj, ekf.omega_world, sw, cfg.bat, up)
    # Camera-only orientation from the pink centroids: quaternion + its rate (independent check)
    cam_orient, cam_vs_imu = None, {}
    try:
        cam_orient = camera_orientation(t_cam, axis_w)
        cam_vs_imu = compare_with_imu(cam_orient, ekf.t, ekf.omega_world, traj.axis,
                                      (sw.t_onset, sw.t_end))
        metrics.attack_angle_cam_deg, metrics.vertical_bat_angle_cam_deg = camera_angles(
            t_cam, knob_w, axis_w, metrics.t_contact, up, cfg.bat.sweet_spot_s_m,
            cfg.swing.max_camera_gap_s, cam_orient)
    except ValueError:
        pass
    notes = ((coach or RuleBasedCoach()).notes(metrics) if metrics.speed_reliable
             else [metrics.speed_note])
    tm["metrics"] = (time.perf_counter() - t1) * 1e3
    marker_fill = fill_markers(traj, cfg.bat, cam.t[cm], {m: p[cm] for m, p in cam.points.items()})
    marker_fill.fps = fps
    _quality_gate(metrics, cfg, corr if cfg.sync.use_xcorr else None, cal.rms_axis_deg,
                  marker_fill.summary((sw.t_onset, sw.t_end)))
    if not metrics.speed_reliable:
        notes = [metrics.speed_note]
    replay = camera_guided_replay(traj, t_cam, knob_w, axis_w, acc_world, acc_valid,
                                 cfg.swing.max_camera_gap_s, cfg.swing.max_display_fill_s)
    if replay is not None:
        t_ref = metrics.t_contact if metrics.contact_detected else sw.t_peak
        replay.t_end_display = display_end(replay, float(t_ref), sw.t_end, cfg.bat.sweet_spot_s_m)
    tm["total"] = (time.perf_counter() - t_start) * 1e3

    res = SwingResult(swing=sw, metrics=metrics, notes=notes, traj=traj, ekf=ekf, calib=cal, up=up,
                      time_offset_s=offset, sync_corr=corr, camera_coverage=coverage,
                      timings_ms=tm, cam_t=t_cam, cam_knob=knob_w, cam_axis=axis_w,
                      markers=marker_fill, camera_rejected=rejected,
                      cam_orient=cam_orient, cam_vs_imu=cam_vs_imu, replay=replay,
                      imu_gaps=int(imu_gap.sum()), band_flips=band_flips)
    if verbose:
        print(json.dumps(res.diagnostics(), indent=2))
    return res


