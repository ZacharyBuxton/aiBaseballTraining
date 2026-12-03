"""Optical support checks. Missing observations are uncertainty, not measured motion."""
import numpy as np
from itertools import combinations

from .data import CameraData


def clean_camera(cam, marker_s):
    """Reject inconsistent rigid geometry and isolated position spikes; retain raw files."""
    pts = {m: p.copy() for m, p in cam.points.items()}
    ids = [m for m in marker_s if m in pts]
    bad = np.zeros(len(cam.t), bool)
    # Keep a unique largest consistent subset. One bad band must not erase a good pair.
    # Ambiguous ties are rejected rather than silently choosing a new band identity.
    for i in range(len(cam.t)):
        seen = [m for m in ids if np.isfinite(pts[m][i]).all()]
        for size in range(len(seen), 1, -1):
            choices = []
            for subset in combinations(seen, size):
                if all(abs(np.linalg.norm(pts[a][i]-pts[b][i])-abs(marker_s[a]-marker_s[b]))
                       <= max(.05, .2*abs(marker_s[a]-marker_s[b]))
                       for a, b in combinations(subset, 2)):
                    choices.append(subset)
            if choices:
                keep = set(choices[0]) if len(choices) == 1 else set()
                break
        else:
            keep = set(seen) if len(seen) < 2 else set()
        for m in seen:
            if m not in keep:
                pts[m][i] = np.nan
                bad[i] = True
    # A single erroneous stereo fix should not become a derivative spike. Test a point
    # against its two close neighbours, without enforcing a maximum bat speed.
    for p in pts.values():
        spikes = []
        for i in range(1, len(cam.t) - 1):
            dt = cam.t[i + 1] - cam.t[i - 1]
            if 0 < dt <= .05 and np.isfinite(p[i - 1:i + 2]).all():
                f = (cam.t[i] - cam.t[i - 1]) / dt
                residual = np.linalg.norm(p[i] - ((1-f)*p[i-1] + f*p[i+1]))
                if residual > .15:
                    spikes.append(i)
                    bad[i] = True
        p[spikes] = np.nan
    return CameraData(cam.t.copy(), pts, cam.gravity_cam, cam.meta), int(bad.sum())


def optical_support(t, t_camera, max_gap_s=.06, guard_s=.04):
    """True only inside short, bracketed camera intervals, away from long-gap edges."""
    t = np.asarray(t)
    tc = np.unique(np.asarray(t_camera))
    valid = np.zeros(len(t), bool)
    if len(tc) < 2:
        return valid
    for left, right in zip(tc[:-1], tc[1:]):
        if right-left <= max_gap_s:
            valid |= (t >= left) & (t <= right)
    for left, right in zip(tc[:-1], tc[1:]):
        if right-left > max_gap_s:
            valid[(t >= left-guard_s) & (t <= right+guard_s)] = False
    return valid



def _rotate(v, w, dt):
    """Rotate unit vector v by angular velocity w (rad/s) for dt seconds (Rodrigues)."""
    ang = np.linalg.norm(w) * dt
    if ang < 1e-9:
        return v
    k = w / np.linalg.norm(w)
    return v * np.cos(ang) + np.cross(k, v) * np.sin(ang) + k * (k @ v) * (1 - np.cos(ang))


def fix_band_reversals(cam, marker_s, up=None, reset_gap_s=.15):
    """Undo end-for-end label flips of the pink bands.

    With near-equal band spacing the labeler cannot always tell the knob end, so mid-swing some
    frames come back reversed (pink_1 <-> pink_3) and the drawn bat "reverses". Each frame's
    knob->tip direction is compared with where the bat should point now: the previous frame AS
    CORRECTED (so one bad frame never cascades), rotated on at the bat's recent rotation rate (so
    a fast swing across a short occlusion is not mistaken for a flip). If it points the other
    way, its labels are reversed. After reset_gap_s out of sight the labeler's choice is kept.
    Returns (CameraData, frames_fixed).
    """
    ids = sorted((m for m in marker_s if m in cam.points), key=lambda m: marker_s[m])
    pts = {m: cam.points[m].copy() for m in cam.points}
    fixed, hist = 0, []                                 # hist: recent (t, corrected direction)
    for i in range(len(cam.t)):
        ms = [m for m in ids if np.isfinite(pts[m][i]).all()]
        if len(ms) < 2:
            continue
        d = pts[ms[-1]][i] - pts[ms[0]][i]
        d = d / max(np.linalg.norm(d), 1e-9)
        t = cam.t[i]
        if hist and t - hist[-1][0] > reset_gap_s:
            hist = []
        if hist:
            t1, d1 = hist[-1]
            pred = d1
            if t - t1 > .02:                            # across a gap: carry the recent rotation on
                old = [h for h in hist if t1 - h[0] >= .03]
                if old:
                    t0, d0 = old[-1]
                    w = np.cross(d0, d1) / (t1 - t0)
                    w *= np.arcsin(min(1.0, np.linalg.norm(np.cross(d0, d1)))) / max(np.linalg.norm(np.cross(d0, d1)), 1e-9)
                    pred = _rotate(d1, w, t - t1)
            if d @ pred < 0:
                vals = [pts[m][i].copy() for m in ms]
                for m, v in zip(ms, vals[::-1]):
                    pts[m][i] = v
                d = -d
                fixed += 1
        hist = [h for h in hist + [(t, d)] if t - h[0] <= .08]
    return CameraData(cam.t.copy(), pts, cam.gravity_cam, cam.meta), fixed


def lowpass_camera(cam, cutoff_hz=15.0, order=2):
    """Zero-phase Butterworth low-pass on each band's 3D track (hand tremor / stereo jitter).

    Applied per continuous run of frames, so it never smears across a tracking gap. Runs too
    short to filter are left as measured. cutoff_hz <= 0 turns it off.
    """
    if not cutoff_hz or cutoff_hz <= 0 or len(cam.t) < 8:
        return cam
    from scipy.signal import butter, filtfilt
    dt = float(np.median(np.diff(cam.t)))
    fs = 1.0 / dt
    if cutoff_hz >= .45 * fs:
        return cam
    b, a = butter(order, cutoff_hz / (fs / 2))
    pts = {}
    for m, p in cam.points.items():
        q = p.copy()
        ok = np.isfinite(q).all(axis=1)
        brk = np.r_[True, np.diff(cam.t) > 2.5 * dt]
        start = None
        for i in range(len(q) + 1):
            good = i < len(q) and ok[i] and not (start is not None and brk[i])
            if good and start is None:
                start = i
            elif not good and start is not None:
                if i - start > 3 * max(len(a), len(b)):
                    q[start:i] = filtfilt(b, a, q[start:i], axis=0)
                start = i if (i < len(q) and ok[i]) else None
        pts[m] = q
    return CameraData(cam.t.copy(), pts, cam.gravity_cam, cam.meta)


def lowpass_signal(t, x, cutoff_hz=15.0, order=2):
    """Same filter for a 1-D sampled signal (the IMU rate used for time alignment)."""
    if not cutoff_hz or cutoff_hz <= 0 or len(t) < 16:
        return x
    from scipy.signal import butter, filtfilt
    fs = 1.0 / float(np.median(np.diff(t)))
    if cutoff_hz >= .45 * fs:
        return x
    b, a = butter(order, cutoff_hz / (fs / 2))
    return filtfilt(b, a, x)


def lowpass_bat_line(t, knob, axis, cutoff_hz=15.0, order=2):
    """Zero-phase low-pass on the per-frame bat line (knob point and axis direction).

    Gaps are bridged by interpolation only to give the filter context; frames without a camera
    line stay NaN, so nothing is invented. This removes the stereo/tremor jitter that otherwise
    shows up as huge rotation-rate spikes (and wrecks camera/IMU time alignment).
    """
    if not cutoff_hz or cutoff_hz <= 0 or len(t) < 16:
        return knob, axis
    from scipy.signal import butter, filtfilt
    from .sync import fill_nans
    ok = np.isfinite(knob).all(axis=1) & np.isfinite(axis).all(axis=1)
    if ok.sum() < 16:
        return knob, axis
    fs = 1.0 / float(np.median(np.diff(t)))
    if cutoff_hz >= .45 * fs:
        return knob, axis
    b, a = butter(order, cutoff_hz / (fs / 2))
    k = filtfilt(b, a, fill_nans(t, knob), axis=0)
    u = filtfilt(b, a, fill_nans(t, axis), axis=0)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    k[~ok] = np.nan
    u[~ok] = np.nan
    return k, u
