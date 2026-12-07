"""
run.py -- the one entry point for the AI Baseball Training pipeline.

  # Offline: process a recorded session (camera JSONL from track_bat.py + IMU CSV from the reader)
  python -m aibaseball.run process --cam sessions/s1/camera.jsonl --imu sessions/s1/imu.csv --out sessions/s1/out

  # Recommended for accuracy: record everything now, process every swing afterwards
  python -m aibaseball.run capture --port /dev/ttyUSB0          # Ctrl+C when done
  python -m aibaseball.run postprocess --session sessions/capture_20261105_141500

  # Always-on (advisor, Nov 5): stream camera + IMU continuously, IMU acceleration triggers each swing
  python -m aibaseball.run --config aibaseball_config.json stream --port /dev/ttyUSB0
  # (python3 run_stream.py does the same with run_schema's measured config)

  # Live on the Jetson (start track_bat.py and aibaseball.imu.reader first; see docs/RUNBOOK.md)
  python -m aibaseball.run live --session-dir sessions

  # No hardware: simulate a swing and run it through the full pipeline
  python -m aibaseball.run simulate --out sessions/sim --seed 3

  # Accuracy / latency check against simulated ground truth
  python -m aibaseball.run validate --n 20

  # Write the default config so it can be edited (bat marker distances etc.)
  python -m aibaseball.run dump-config > aibaseball_config.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque

import numpy as np

from .config import FusionConfig, load_config
from .data import (CameraData, imu_from_samples, load_camera_jsonl, load_imu_csv,
                   payloads_to_camera, gravity_from_meta)
from .pipeline import NoSwingError, process_swing
from .swing import LiveSwingDetector, detect_swings, detect_swings_imu, impact_source


def _print_summary(res, out_dir=None):
    m = res.metrics
    number = lambda v: f"{v:.1f}" if np.isfinite(v) else "unavailable"
    print(f"\n=== Swing @ {time.strftime('%H:%M:%S', time.localtime(m.t_contact))} ===")
    print(f"  estimated barrel speed {number(m.bat_speed_mph)} mph   (peak {number(m.peak_bat_speed_mph)})")
    print(f"  estimated hand speed   {number(m.peak_hand_speed_mph)} mph")
    if not m.speed_reliable:
        print(f"  [tracking quality] {m.speed_note}")
    ang = lambda v: f"{v:+.1f} deg" if np.isfinite(v) else "unavailable (no camera pose at contact)"
    cam = lambda v: f"{v:+.1f}" if np.isfinite(v) else "n/a"
    print(f"  ATTACK ANGLE         {ang(m.attack_angle_deg):>12s}   camera-only {cam(m.attack_angle_cam_deg)}"
          f"   (Blast target +6 to +14)")
    print(f"  VERTICAL BAT ANGLE   {ang(m.vertical_bat_angle_deg):>12s}   camera-only "
          f"{cam(m.vertical_bat_angle_cam_deg)}   (Blast college -23 to -33)")
    print(f"  time to contact {m.time_to_contact_s * 1e3:5.0f} ms   "
          f"{'(impact detected)' if m.contact_detected else '(dry swing)'}")
    for n in res.notes:
        print(f"  * {n}")
    d = res.diagnostics()
    print(f"  [sync {d['time_offset_ms']:+.1f} ms, coverage {d['camera_coverage']:.0%}, "
          f"calib {d['calib_rms_axis_deg']:.1f} deg, fused in {d['timings_ms']['total']:.0f} ms]")
    if out_dir:
        print(f"  saved -> {out_dir}")


def cmd_process(a, cfg: FusionConfig) -> int:
    cam = load_camera_jsonl(a.cam, list(cfg.bat.marker_s_m))
    imu = load_imu_csv(a.imu)
    swings = detect_swings_imu(imu, cfg)
    if not swings:
        print("No swings found in the IMU data.")
        return 1
    print(f"Found {len(swings)} swing(s).")
    idxs = range(len(swings)) if a.all else [a.swing]
    out_base = a.out or os.path.join(os.path.dirname(os.path.abspath(a.cam)), "out")
    for i in idxs:
        res = process_swing(cam, imu, cfg, swing_index=i)
        out_dir = out_base if len(idxs) == 1 else os.path.join(out_base, f"swing_{i:02d}")
        res.save(out_dir, cfg.bat)
        _print_summary(res, out_dir)
        if not a.no_render:
            from .render import render_swing
            cfg.render.show = not a.no_show
            cfg.render.save_mp4 = a.mp4
            fig = render_swing(res, cfg.bat, cfg.render, out_dir)
            if fig is not None:
                import matplotlib.pyplot as plt
                plt.show()
    return 0


def cmd_simulate(a, cfg: FusionConfig) -> int:
    from .simulate import SimParams, simulate, write_session
    sim = simulate(SimParams(seed=a.seed, contact=not a.no_contact), cfg)
    paths = write_session(sim, a.out)
    print(f"Simulated session written to {a.out}")
    print("Ground truth:", json.dumps(sim["truth"]["metrics"], indent=2))
    a.cam, a.imu, a.all, a.swing = paths["camera"], paths["imu"], False, -1
    a.out = os.path.join(a.out, "out")
    return cmd_process(a, cfg)


def cmd_validate(a, cfg: FusionConfig) -> int:
    from .validate import run
    s = run(a.n, a.seed, cfg)
    return 0 if (s["pass_speed_5pct"] and s["pass_latency_5s"]) else 1


class _Recorder:
    """Keeps raw live data on disk so every live swing can be re-processed offline."""

    def __init__(self, session_dir):
        os.makedirs(session_dir, exist_ok=True)
        self.dir = session_dir
        self.cam = open(os.path.join(session_dir, "camera.jsonl"), "a", buffering=1)
        from .imu.reader import CsvSink
        self.imu_path = os.path.join(session_dir, "imu.csv")
        self.imu = open(self.imu_path, "a", buffering=1)
        if self.imu.tell() == 0:
            from .imu.frames import CSV_COLUMNS
            self.imu.write(",".join(CSV_COLUMNS) + "\n")
        self.tx0 = self.h0 = None

    def camera(self, line: str):
        self.cam.write(line.strip() + "\n")

    def imu_sample(self, s: dict):
        if self.tx0 is None:
            self.tx0, self.h0 = s["tx_us"], s["ts_ns_host"]
        a, g, h, hf = s["accel"], s["gyro"], s["accel_hg"], s.get("hf", [0, 0, 0])
        self.imu.write(",".join(str(v) for v in [
            s["tx_us"], ((s["tx_us"] - self.tx0) % 2 ** 32) / 1e6, (s["ts_ns_host"] - self.h0) / 1e9,
            4095, *a, *g, *h, *hf, s["ts_ns_host"], int(s.get("impact_flag", 0))]) + "\n")

    def close(self):
        self.cam.close(); self.imu.close()


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cmd_capture(a, cfg: FusionConfig) -> int:
    """
    Capture accurate data, process after the fact.

    Phase 1 (during the session): the ZED records every frame to an SVO with NO marker
    detection (track_bat.py --record-only), and the IMU reader logs every sample to CSV. Nothing
    competes for the 8.3 ms frame budget, so no frames are dropped to processing.
    Phase 2 (after Ctrl+C or --seconds): every recorded frame is run through marker detection
    (track_bat.py --svo, which never skips frames), then every swing goes through the fusion
    pipeline with the Kalman smoother and the per-marker gap filling.
    """
    import signal
    import subprocess

    session = os.path.abspath(os.path.join(a.session_dir, time.strftime("capture_%Y%m%d_%H%M%S")))
    os.makedirs(session, exist_ok=True)
    svo = os.path.join(session, "camera.svo2")
    imu_csv = os.path.join(session, "imu.csv")
    py = sys.executable
    cam_cmd = [py, os.path.join(REPO_ROOT, "Cameras", "track_bat.py"), "--record", svo,
               "--record-only", "--codec", a.codec, "--quiet"]
    if a.cam_config:
        cam_cmd += ["--config", a.cam_config]
    imu_cmd = [py, "-m", "aibaseball.imu.reader", "--csv", imu_csv, "--no-zmq", "--quiet"]
    if a.port:
        imu_cmd += ["--port", a.port]
    if a.config:
        imu_cmd += ["--config", a.config]

    print(f"Capture session: {session}")
    # own sessions so a terminal Ctrl+C reaches only us; we forward exactly one SIGINT each
    procs = []
    if not a.no_camera:
        procs.append(("camera", subprocess.Popen(cam_cmd, cwd=REPO_ROOT, start_new_session=True)))
    procs.append(("imu", subprocess.Popen(imu_cmd, cwd=REPO_ROOT, start_new_session=True)))
    t0 = time.time()
    print("Recording camera + IMU. Hold still ~1 s in the stance before each swing. "
          "Ctrl+C to stop." + (f" (auto-stop after {a.seconds:.0f} s)" if a.seconds else ""))
    try:
        while True:
            time.sleep(0.5)
            dead = [n for n, p in procs if p.poll() is not None]
            if dead:
                print(f"\n[capture] {', '.join(dead)} process exited early -- stopping.")
                break
            if a.seconds and time.time() - t0 >= a.seconds:
                break
    except KeyboardInterrupt:
        pass
    for _, p in procs:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
    for n, p in procs:
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            print(f"[capture] {n} did not stop; terminating")
            p.terminate()
    print(f"Stopped after {time.time() - t0:.1f} s.")
    if a.no_process:
        print(f"Process later with: python -m aibaseball.run postprocess --session {session}")
        return 0
    a.session = session
    return cmd_postprocess(a, cfg)


def cmd_postprocess(a, cfg: FusionConfig) -> int:
    """Phase 2 of capture: detect markers in every recorded frame, then fuse every swing."""
    import subprocess
    session = os.path.abspath(a.session)
    svo = os.path.join(session, "camera.svo2")
    cam_jsonl = os.path.join(session, "camera.jsonl")
    imu_csv = os.path.join(session, "imu.csv")
    if not os.path.exists(cam_jsonl) or getattr(a, "redetect", False):
        if not os.path.exists(svo):
            print(f"No camera.jsonl or camera.svo2 in {session}")
            return 1
        if os.path.exists(cam_jsonl):
            os.remove(cam_jsonl)            # track_bat appends; start clean
        cmd = [sys.executable, os.path.join(REPO_ROOT, "Cameras", "track_bat.py"), "--svo", svo,
               "--jsonl", cam_jsonl, "--no-zmq", "--quiet"]
        if getattr(a, "cam_config", None):
            cmd += ["--config", a.cam_config]
        if getattr(a, "config", None):
            cmd += ["--bat-config", a.config]      # measured pink band distances -> labeler
        print("Detecting pink bands in every recorded frame ...")
        rc = subprocess.call(cmd, cwd=REPO_ROOT)
        if rc != 0 or not os.path.exists(cam_jsonl):
            print("[postprocess] marker detection on the SVO failed")
            return 1
    a.cam, a.imu, a.all, a.swing = cam_jsonl, imu_csv, True, -1
    a.out = os.path.join(session, "out")
    return cmd_process(a, cfg)


def make_ring(cfg: FusionConfig):
    """The advisor's ring buffer, configured from cfg.swing (trigger + window size)."""
    from .ring import SwingRing
    sw = cfg.swing
    if sw.trigger_source == "gyro":
        sig, thr = (lambda s: float(np.linalg.norm(s["gyro"]))), sw.trigger_rads
    else:
        from .swing import trigger_signal
        sig = lambda s: float(trigger_signal(np.asarray([s["gyro"]], float),
                                             np.asarray([s["accel"]], float), sw, 1e9)[0][0])
        thr = sw.trigger_accel_ms2
    return SwingRing(sw.ring_pre_frames, sw.ring_post_frames, thr, signal_of=sig,
                     max_dt_s=sw.ring_max_dt_us * 1e-6)


def process_window(imu_w, payloads, cfg: FusionConfig, gravity=None, t_trigger=None):
    """Fuse one ring-buffer window. Returns a SwingResult, or None (reason printed)."""
    if len(payloads) < 10:
        print(f"\n[live] swing triggered but only {len(payloads)} camera frames in its window -- "
              "is the camera publishing and seeing the pink bands?")
        return None
    cam = payloads_to_camera(payloads, list(cfg.bat.marker_s_m))
    cam.gravity_cam = gravity
    try:
        return process_swing(cam, imu_w, cfg, t_trigger=t_trigger)
    except Exception as e:          # keep the session alive on a bad swing
        print(f"\n[live] could not process swing: {e}")
        return None


def cmd_live(a, cfg: FusionConfig) -> int:
    """
    Always-on consumer: camera payloads (track_bat.py, live pink detection) and IMU samples
    (aibaseball.imu.reader) stream in continuously. The IMU samples go through the advisor's ring
    buffer (aibaseball.ring): a rising edge of |omega| > 10 rad/s with a full 1.5 s pre-roll starts a
    window; 0.75 s later the window (2.25 s of IMU) plus the camera frames over the same span are
    fused and rendered. The streams never stop between swings.
    """
    import zmq
    from .data import gravity_from_meta
    ctx = zmq.Context.instance()
    cam_sock = ctx.socket(zmq.PULL); cam_sock.connect(a.camera_zmq or cfg.camera_zmq)
    imu_sock = ctx.socket(zmq.PULL); imu_sock.connect(a.imu_zmq or cfg.imu_zmq)
    poller = zmq.Poller()
    poller.register(cam_sock, zmq.POLLIN); poller.register(imu_sock, zmq.POLLIN)

    session = getattr(a, "session_path", None) or os.path.join(
        a.session_dir, time.strftime("session_%Y%m%d_%H%M%S"))
    os.makedirs(session, exist_ok=True)
    rec = None if getattr(a, "no_record", False) else _Recorder(session)
    print(f"Live: camera <- {a.camera_zmq or cfg.camera_zmq}, IMU <- {a.imu_zmq or cfg.imu_zmq}")
    print(f"Session: {session}")
    print(f"Trigger: {cfg.swing.trigger_source} > "
          f"{cfg.swing.trigger_rads if cfg.swing.trigger_source == 'gyro' else cfg.swing.trigger_accel_ms2}"
          f" {'rad/s' if cfg.swing.trigger_source == 'gyro' else 'm/s^2'}. Hold the stance ~1 s, "
          "swing, HOLD THE FINISH still. Ctrl+C to quit.")

    from .imu.frames import TxClock
    from .ring import CameraRing, SwingRing
    sw_cfg = cfg.swing
    rate = cfg.imu.nominal_rate_hz
    window_s = (sw_cfg.ring_pre_frames + sw_cfg.ring_post_frames) / rate
    ring = make_ring(cfg)
    cam_ring = CameraRing(seconds=window_s + 6.0)
    clock = TxClock()
    gravity = None
    meta_path = getattr(a, "camera_meta", None)
    show = not a.no_show
    if show:
        import matplotlib.pyplot as plt
        plt.ion()
    n_swings = 0
    last_status = time.time()
    pending = []                     # ring windows waiting for the camera to catch up
    print(f"Ring buffer: {sw_cfg.ring_pre_frames} frames before + {sw_cfg.ring_post_frames} from "
          f"the trigger ({window_s:.1f} s).")
    try:
        while True:
            events = dict(poller.poll(20))
            if cam_sock in events:
                while True:
                    try:
                        msg = cam_sock.recv_string(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if rec:
                        rec.camera(msg)
                    cam_ring.push(json.loads(msg))
            if imu_sock in events:
                while True:
                    try:
                        msg = imu_sock.recv_string(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    for smp in json.loads(msg).get("samples", []):
                        if rec:
                            rec.imu_sample(smp)
                        smp["t_dev_s"] = clock(int(smp["tx_us"])) * 1e-6
                        win = ring.push(smp)
                        if win is not None:
                            print(f"\n[trigger] swing window complete ({len(win.samples)} frames)")
                            pending.append((win, time.time()))
            if gravity is None and meta_path and os.path.exists(meta_path):
                try:
                    with open(meta_path) as f:
                        gravity = gravity_from_meta(json.load(f))
                    if gravity is not None:
                        print(f"\n[live] camera gravity from ZED IMU: {np.round(gravity, 2)}")
                except (OSError, ValueError):
                    pass

            now = time.time()
            if now - last_status > 2.0:
                last_status = now
                print(f"\r  {ring.progress:32s} camera {len(cam_ring.buf):5d}  swings {n_swings}  "
                      f"waiting {len(pending)}", end="", flush=True)
            if show:
                plt.pause(0.001)
            if not pending:
                continue
            win, t_done = pending[0]
            imu_w = imu_from_samples(win.samples)
            w0, w1 = imu_w.t[0], imu_w.t[-1]
            if cam_ring.latest_t() < w1 and now - t_done < 1.5:
                continue                       # wait for the camera to deliver the window
            pending.pop(0)
            t_detect = time.perf_counter()
            res = process_window(imu_w, cam_ring.cut(w0 - 0.3, w1 + 0.3), cfg, gravity,
                                 float(imu_w.t[win.trigger_index]))
            if res is None:
                continue
            n_swings += 1
            out_dir = os.path.join(session, f"swing_{n_swings:02d}")
            res.save(out_dir, cfg.bat)
            _print_summary(res, out_dir)
            if not a.no_render:
                from .render import render_swing
                cfg.render.show = show
                if show:
                    plt.close("all")
                render_swing(res, cfg.bat, cfg.render, out_dir, title=f"Swing {n_swings}")
                if show:
                    plt.pause(0.05)
            latency = time.perf_counter() - t_detect
            print(f"  window complete -> render: {latency:.2f} s (spec < 5 s)")
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        if rec:
            rec.close()
    return 0


def cmd_stream(a, cfg: FusionConfig) -> int:
    """
    One command for always-on capture: starts the camera tracker (live pink detection,
    continuous JSONL), the IMU reader (continuous CSV), and the live consumer (IMU trigger ->
    fuse -> render). Every frame and every IMU sample of the session is kept on disk, so any
    swing can be re-run later with `aibaseball.run process --cam ... --imu ... --all`.
    """
    import signal
    import subprocess

    session = os.path.abspath(os.path.join(a.session_dir, time.strftime("stream_%Y%m%d_%H%M%S")))
    os.makedirs(session, exist_ok=True)
    py = sys.executable
    cam_jsonl = os.path.join(session, "camera.jsonl")
    cam_cmd = [py, "-u", os.path.join(REPO_ROOT, "Cameras", "track_bat.py"), "--jsonl", cam_jsonl,
               "--quiet", "--zmq-bind", "tcp://*:5557"]
    if a.cam_config:
        cam_cmd += ["--config", a.cam_config]
    if a.config:
        cam_cmd += ["--bat-config", a.config]
    imu_cmd = [py, "-u", "-m", "aibaseball.imu.reader", "--csv", os.path.join(session, "imu.csv"),
               "--zmq-bind", "tcp://*:5558", "--quiet"]
    if a.port:
        imu_cmd += ["--port", a.port]
    if a.config:
        imu_cmd += ["--config", a.config]
    logs, procs = [], []
    for name, cmd in (("imu", imu_cmd), ("camera", cam_cmd)):
        log = open(os.path.join(session, name + ".log"), "w")
        logs.append(log)
        procs.append((name, subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)))
    print(f"Started IMU reader and camera tracker (logs in {session}).")
    a.session_path, a.no_record = session, True
    a.camera_meta = cam_jsonl + ".meta.json"
    a.camera_zmq = a.imu_zmq = None
    rc = 0
    try:
        time.sleep(2.0)
        dead = [n for n, p in procs if p.poll() is not None]
        if dead:
            print(f"[stream] {', '.join(dead)} exited at startup -- see its .log in {session}")
            rc = 1
        else:
            rc = cmd_live(a, cfg)
    finally:
        for _, p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for n, p in procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.terminate()
        for log in logs:
            log.close()
    print(f"Session kept: {session}  (camera.jsonl, imu.csv, swing_NN/)")
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AI Baseball Training pipeline")
    ap.add_argument("--config", help="JSON config (python -m aibaseball.run dump-config)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("process", help="process a recorded session")
    p.add_argument("--cam", required=True, help="camera JSONL from Cameras/track_bat.py --jsonl")
    p.add_argument("--imu", required=True, help="IMU CSV from aibaseball.imu.reader --csv")
    p.add_argument("--out", help="output folder (default: <cam dir>/out)")
    p.add_argument("--swing", type=int, default=-1, help="which swing (default: last)")
    p.add_argument("--all", action="store_true", help="process every swing in the files")

    s = sub.add_parser("simulate", help="simulate a swing and process it")
    s.add_argument("--out", default="sessions/sim")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no-contact", action="store_true")

    lv = sub.add_parser("live", help="live: consume track_bat + IMU reader over ZMQ")
    lv.add_argument("--session-dir", default="sessions")
    lv.add_argument("--camera-zmq", help="default tcp://127.0.0.1:5557")
    lv.add_argument("--imu-zmq", help="default tcp://127.0.0.1:5558")

    cp = sub.add_parser("capture", help="record camera + IMU now, process every swing afterwards")
    cp.add_argument("--session-dir", default="sessions")
    cp.add_argument("--port", help="IMU radio serial port (default: auto)")
    cp.add_argument("--codec", default="h265", help="SVO codec; use lossless-cpu on an Orin Nano")
    cp.add_argument("--cam-config", help="Cameras/ JSON config (marker hues, exposure)")
    cp.add_argument("--seconds", type=float, default=0.0, help="auto-stop after N seconds")
    cp.add_argument("--no-process", action="store_true", help="only record; run postprocess later")
    cp.add_argument("--no-camera", action="store_true", help=argparse.SUPPRESS)

    pp = sub.add_parser("postprocess", help="process a capture session folder")
    pp.add_argument("--session", required=True, help="sessions/capture_YYYYmmdd_HHMMSS")
    pp.add_argument("--cam-config", help="Cameras/ JSON config used for marker detection")
    pp.add_argument("--redetect", action="store_true", help="re-run marker detection on the SVO")

    st = sub.add_parser("stream", help="always-on: camera + IMU stream, IMU-triggered swings")
    st.add_argument("--session-dir", default="sessions")
    st.add_argument("--port", help="IMU radio serial port (default: auto)")
    st.add_argument("--cam-config", help="Cameras/ JSON config (pink hue, exposure, fps)")

    for q in (p, s, lv, cp, pp, st):
        q.add_argument("--no-show", action="store_true", help="don't open a window (still saves PNG)")
        q.add_argument("--no-render", action="store_true", help="skip rendering entirely")
        q.add_argument("--mp4", action="store_true", help="also save swing.mp4 (needs ffmpeg)")

    v = sub.add_parser("validate", help="accuracy/latency vs simulated ground truth")
    v.add_argument("--n", type=int, default=20)
    v.add_argument("--seed", type=int, default=100)

    sub.add_parser("dump-config", help="print the default config JSON")

    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "dump-config":
        print(json.dumps(cfg.to_dict(), indent=2))
        return 0
    try:
        return {"process": cmd_process, "simulate": cmd_simulate, "validate": cmd_validate,
                "live": cmd_live, "capture": cmd_capture, "stream": cmd_stream,
                "postprocess": cmd_postprocess}[a.cmd](a, cfg)
    except NoSwingError as e:
        print(f"[aibaseball] {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

