"""
render.py -- 3D swing replay window (matplotlib; runs on the Jetson with no extra installs).

Layout (the original simple render):
  title  speed headline, then attack angle and vertical bat angle
  left   3D view: the bat at contact and the sweet-spot path (dashed = IMU-filled)
  right  barrel speed vs time, with a cursor that follows playback

Controls: Play/Pause button, time slider, mouse-drag to orbit. Space = play/pause.

    python -m aibaseball.run process --cam sessions/x/camera.jsonl --imu sessions/x/imu.csv
    (render_swing() is called for you; use --no-show on a headless box to only write PNGs)
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .config import BatConfig, RenderConfig
from .metrics import MPS_TO_MPH


def _display_basis(up: np.ndarray) -> np.ndarray:
    """Rows = display x, y, z expressed in camera coords. z = up, x = camera-right levelled."""
    z = up / np.linalg.norm(up)
    x = np.array([1.0, 0, 0]) - z * z[0]
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def _set_equal(ax, pts):
    c = (pts.max(0) + pts.min(0)) / 2
    r = (pts.max(0) - pts.min(0)).max() / 2 * 1.1
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def render_swing(result, bat: BatConfig, rcfg: RenderConfig = RenderConfig(),
                 out_dir: Optional[str] = None, title: str = "AI Baseball Training swing"):
    """One bat, one path, one speed chart; stop at swing end (the original simple render).

    The bat and its path come from the camera-led replay (the same poses as the web page);
    dashed path = IMU-bridged estimate between camera poses. Speed comes from the metric track.
    """
    import matplotlib
    if not rcfg.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider

    tr, sw, m = result.traj, result.swing, result.metrics
    replay = getattr(result, "replay", None)
    pose = replay.traj if replay is not None else tr
    tp = pose.t
    first = int(np.clip(np.searchsorted(tp, sw.t_onset - .10), 0, len(tp) - 1))
    t_stop = getattr(result, "display_end", sw.t_end)      # follow-through noise is cut off
    last = int(np.clip(np.searchsorted(tp, t_stop, side="right") - 1, first, len(tp) - 1))
    if last <= first:
        raise ValueError("Swing window is too short to render")
    visible = np.isfinite(pose.knob).all(axis=1) & np.isfinite(pose.axis).all(axis=1)
    estimated = (replay.estimated if replay is not None else
                 ~(np.ones(len(tp), bool) if tr.valid is None else tr.valid))
    active = (tp >= sw.t_onset) & (tp <= t_stop)
    B = _display_basis(result.up)
    k0 = first + int(np.argmax(visible[first:last + 1])) if visible[first:last + 1].any() else first
    origin = pose.knob[k0]
    D = lambda p: (np.asarray(p) - origin) @ B.T
    knob, tip = D(pose.knob), D(pose.point(bat.length_m))
    path = D(pose.point(bat.sweet_spot_s_m))
    path[~(visible & active)] = np.nan                  # never draw a teleport across hidden poses
    cam_path, est_path = path.copy(), path.copy()
    cam_path[estimated] = np.nan
    est_path[~estimated] = np.nan

    # speed: metric track only (optically supported samples)
    t = tr.t
    valid = np.ones(len(t), bool) if tr.valid is None else tr.valid.copy()
    speed = tr.speed(bat.sweet_spot_s_m) * MPS_TO_MPH
    shown_speed = np.where(valid & (t >= sw.t_onset) & (t <= t_stop) & np.isfinite(speed), speed, np.nan)
    trel_s = t - sw.t_onset
    trel = tp - sw.t_onset

    fig = plt.figure(figsize=(11, 7))
    if fig.canvas.manager and hasattr(fig.canvas.manager, "set_window_title"):
        fig.canvas.manager.set_window_title(title)
    from matplotlib.ticker import MaxNLocator
    ax = fig.add_axes([.02, .24, .6, .64], projection="3d")
    axs = fig.add_axes([.69, .36, .28, .44])
    ax.plot(*cam_path[first:last + 1].T, color="deeppink", lw=2)
    if np.isfinite(est_path[first:last + 1]).any():
        ax.plot(*est_path[first:last + 1].T, color="deeppink", lw=1.6, ls=(0, (3, 2)), alpha=.55,
                label="dashed = IMU-filled between camera frames")
        fig.text(.07, .175, "- - -  dashed = IMU-filled between camera frames", fontsize=8.5, color="0.4")
    sel = visible[first:last + 1]
    points = np.vstack([knob[first:last + 1][sel], tip[first:last + 1][sel]])
    if not len(points):
        points = np.zeros((2, 3))
    _set_equal(ax, points)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):          # few, small ticks: no overlapping labels
        a.set_major_locator(MaxNLocator(4))
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("0.85")
        a._axinfo["grid"]["color"] = (0, 0, 0, .08)
    ax.tick_params(labelsize=7.5, pad=1)
    ax.set_xlabel("x (m)", fontsize=9, labelpad=6); ax.set_ylabel("y (m)", fontsize=9, labelpad=6)
    ax.set_zlabel("up (m)", fontsize=9, labelpad=4)
    ax.view_init(elev=18, azim=-60)
    line, = ax.plot([], [], [], color="0.2", lw=5)
    dots, = ax.plot([], [], [], "o", color="deeppink", ms=6)
    status = ax.text2D(.03, .95, "", transform=ax.transAxes, fontsize=11)
    sf = (t >= sw.t_onset - .10) & (t <= t_stop)
    axs.plot(trel_s[sf], shown_speed[sf], color="deeppink", lw=2)
    axs.set_xlabel("Time from swing start (s)", fontsize=9); axs.set_ylabel("Estimated barrel speed (mph)", fontsize=9)
    axs.tick_params(labelsize=8)
    for side in ("top", "right"):
        axs.spines[side].set_visible(False)
    axs.set_xlim(trel[first], trel[last]); axs.grid(alpha=.25)
    cursor = axs.axvline(0, color="0.3")
    speed_label = "Estimated speed at impact" if m.contact_detected else "Estimated peak barrel speed"
    headline = (speed_label + ": %.1f mph" % (m.bat_speed_mph if m.contact_detected else m.peak_bat_speed_mph)
                if m.speed_reliable else "Barrel speed: unavailable (tracking quality)")
    fig.suptitle(headline, fontsize=15, weight="bold", y=.975)
    # The two angles the advisor wants (Blast definitions), one line under the headline
    deg = lambda v: "%+.1f\u00b0" % v if np.isfinite(v) else "unavailable"
    fig.text(.5, .918, "Attack angle %s     Vertical bat angle %s"
             % (deg(m.attack_angle_deg), deg(m.vertical_bat_angle_deg)),
             ha="center", fontsize=13, color="0.15")
    import textwrap
    footer = ("Dry swing: no impact measured. " if not m.contact_detected else "Impact detected. ")
    footer += "Replay ends with the swing; gaps are hidden. Calibration RMS: %.1f deg. " % result.calib.rms_axis_deg
    footer += m.speed_note
    fig.text(.07, .14, textwrap.fill(footer, 135), fontsize=8.5, color="0.35", va="top", linespacing=1.5)
    spd_at = lambda tt: float(np.interp(tt, t, np.where(np.isfinite(shown_speed), shown_speed, np.nan)))

    def draw(k):
        k = int(np.clip(k, first, last))
        if visible[k]:
            line.set_data_3d(*np.vstack([knob[k], tip[k]]).T)
            p = np.array([D(pose.point(s))[k] for s in bat.marker_s_m.values()])
            dots.set_data_3d(*p.T)
            v = spd_at(tp[k])
            status.set_text("%.3f s | %s" % (trel[k], ("estimate %.1f mph" % v) if np.isfinite(v)
                                              else ("IMU-filled pose" if estimated[k] else "camera pose")))
        else:
            line.set_data_3d([], [], []); dots.set_data_3d([], [], [])
            status.set_text("%.3f s | Tracking gap - pose not shown" % trel[k])
        cursor.set_xdata([trel[k], trel[k]])

    at = int(np.clip(np.searchsorted(tp, m.t_contact), first, last))
    if m.contact_detected:
        at = max(first, at - max(1, int(round(.0025 / np.median(np.diff(tp))))))
    draw(at)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        if rcfg.save_png:
            msg = status.get_text()
            status.set_text("")                         # the moving readout is for the live window only
            fig.savefig(os.path.join(out_dir, "swing.png"), dpi=130)
            status.set_text(msg)
        if rcfg.save_mp4:
            dt = float(np.median(np.diff(tp)))
            frames = np.unique(np.r_[np.arange(first, last, max(1, int(round(dt ** -1 * rcfg.playback_speed / 30)))), last])
            _save_video(fig, draw, frames, os.path.join(out_dir, "swing.mp4"))
            draw(at)
    if not rcfg.show:
        plt.close(fig)
        return None
    slider = Slider(fig.add_axes([.22, .07, .64, .035]), "Time (s)",
                    float(trel[first]), float(trel[last]), valinit=float(trel[first]))
    btn = Button(fig.add_axes([.07, .06, .09, .055]), "Play")
    state = {"k": first, "playing": False}
    step = max(1, int(round(.03 * rcfg.playback_speed / np.median(np.diff(tp)))))

    def slide(v):
        state["k"] = int(np.clip(np.searchsorted(trel, v), first, last))
        draw(state["k"]); fig.canvas.draw_idle()
    slider.on_changed(slide)

    def toggle(_=None):
        if state["k"] >= last:
            state["k"] = first
        state["playing"] = not state["playing"]
        btn.label.set_text("Pause" if state["playing"] else "Play")
    btn.on_clicked(toggle)
    fig.canvas.mpl_connect("key_press_event", lambda e: toggle() if e.key == " " else None)
    timer = fig.canvas.new_timer(interval=30)

    def tick():
        if not state["playing"]:
            return
        state["k"] = min(last, state["k"] + step)
        slider.set_val(float(trel[state["k"]]))
        if state["k"] == last:
            state["playing"] = False
            btn.label.set_text("Replay")
    timer.add_callback(tick); timer.start()
    fig._aibaseball_refs = (slider, btn, timer)
    draw(first); toggle()
    return fig


def _save_video(fig, draw, frames, path):
    try:
        from matplotlib.animation import FFMpegWriter
        w = FFMpegWriter(fps=30)
        with w.saving(fig, path, dpi=90):
            for k in frames:
                draw(k)
                w.grab_frame()
    except Exception as e:      # ffmpeg missing etc.
        print(f"[render] could not write {path}: {e}")


