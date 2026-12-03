"""
track_bat.py

Optical capture subsystem entry point: tracks colored markers on the bat with the
ZED X and publishes their 3D positions to the fusion engine.

Pipeline per frame:
    grab rectified L/R  ->  detect markers in both  ->  3D position per marker
    ->  JSON payload  ->  ZeroMQ PUSH (tcp://*:5557)  [+ optional JSONL log]

3D positions come from one of two sources:
    --depth-source stereo (default)  triangulate the marker centroids directly.
                                     No neural depth, so it's cheap enough for 120 fps.
    --depth-source sdk               look up the ZED SDK point cloud at each left-image
                                     centroid (NEURAL_LIGHT unless the config says otherwise).
                                     Heavier; mainly useful to cross-check the stereo path.

The same code runs on the live camera or on a recorded .svo2 (--svo). If live
processing can't keep up with 120 fps, record first and process the recording:

    python Cameras/track_bat.py --record reports/swing01.svo2 --record-only   # capture, no detection
    python Cameras/track_bat.py --svo reports/swing01.svo2 --jsonl reports/swing01.jsonl

--record-only skips marker detection entirely (fastest, no dropped frames from processing) and
writes <svo>.meta.json with the camera info, calibration and the ZED IMU gravity estimate. When
that SVO is processed later, the gravity estimate is carried into the JSONL's .meta.json.
`python -m aibaseball.run capture` runs this together with the IMU reader for you.

Markers: by default every band is NEON PINK (markers.layout = "bands", n_bands = 3); the bands
are named pink_1 (nearest the knob) .. pink_3 by their order along the bat (band_labeler.py).
markers.layout = "stripe" tracks one long pink stripe (stripe_start / stripe_end);
"colors" is the old one-color-per-marker scheme. Pass --bat-config aibaseball_config.json to share
the measured band distances, which makes the labels more robust.

Other examples:
    python Cameras/track_bat.py --preview                    # live, publish on :5557
    python Cameras/track_bat.py --preview --exposure-us 800 --save-config cage.json
    python Cameras/track_bat.py --config cage.json --jsonl reports/session.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque

import cv2 as cv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config, save_config                                # noqa: E402
from marker_detector import ColorMarkerDetector, draw_detections            # noqa: E402
from payload import FramePublisher, JsonlWriter, build_frame_payload        # noqa: E402
from stereo import print_depth_budget                                       # noqa: E402
from zed_camera import CameraError, ZedCamera                               # noqa: E402
from band_labeler import BandLabeler, band_labels                           # noqa: E402
from frame_points import detect_points, gravity_in_camera                   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="ZED X bat-marker tracker")
    p.add_argument("--config", help="JSON config (see config.py)")
    p.add_argument("--save-config", help="Write the effective config to this path and continue")
    p.add_argument("--svo", help="Process a recorded .svo2 instead of the live camera")
    p.add_argument("--svo-manifest", help="Process the timestamp window in a camera_manifest.json")
    p.add_argument("--record", help="Record the live session to this .svo2 path")
    p.add_argument("--record-dir", help="With --record-only: continuous SVO parts for IMU-triggered windows")
    p.add_argument("--bat-config", help="aibaseball config JSON: reuse its bat.marker_s_m as band distances")
    p.add_argument("--record-only", action="store_true",
                   help="With --record: only record (no detection/publishing); fastest capture")
    p.add_argument("--codec", default=None, choices=sorted(ZedCamera.RECORD_CODECS) + ["auto"],
                   help="SVO codec (default: camera.record_codec, 'auto' = lossless first)")
    p.add_argument("--depth-source", choices=("stereo", "sdk"), default="stereo")
    p.add_argument("--exposure-us", type=int, help="Manual exposure in microseconds")
    p.add_argument("--analog-gain", type=int, help="Analog gain in mdB")
    p.add_argument("--zmq-bind", help="Override the PUSH bind address")
    p.add_argument("--no-zmq", action="store_true", help="Don't open the ZMQ socket")
    p.add_argument("--jsonl", help="Append every payload to this JSONL file")
    p.add_argument("--frame-log", help="CSV of every processed image timestamp, including detection failures")
    p.add_argument("--video", help="Write the left image with tracking drawn on it (MP4) for the web app")
    p.add_argument("--camera-id", help="camera_id field in payloads")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = no limit)")
    p.add_argument("--preview", action="store_true", help="Show annotated left/right images")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def apply_overrides(cfg, args):
    if getattr(args, "codec", None) is None:
        args.codec = getattr(cfg.camera, "record_codec", "auto") or "auto"
    if args.exposure_us is not None:
        cfg.camera.exposure_us = args.exposure_us
    if args.analog_gain is not None:
        cfg.camera.analog_gain_mdb = args.analog_gain
    if args.depth_source == "sdk" and cfg.camera.depth_mode.upper() == "NONE":
        cfg.camera.depth_mode = "NEURAL_LIGHT"
    if args.depth_source == "stereo":
        cfg.camera.depth_mode = "NONE"
    if args.zmq_bind:
        cfg.output.zmq_bind = args.zmq_bind
    if args.no_zmq:
        cfg.output.zmq_bind = None
    if args.jsonl:
        cfg.output.jsonl_path = args.jsonl
    if args.camera_id:
        cfg.output.camera_id = args.camera_id
    if getattr(args, "bat_config", None) and cfg.markers.layout != "colors":
        with open(args.bat_config) as f:
            s_m = json.load(f).get("bat", {}).get("marker_s_m", {})
        want = band_labels(cfg.markers.layout, cfg.markers.n_bands)
        if all(k in s_m for k in want):
            cfg.markers.band_s_m = [float(s_m[k]) for k in want]
    return cfg


def record_only(cam, cfg, args) -> int:
    """Record the live camera to an SVO as fast as possible; detection happens later."""
    info = cam.info()
    os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
    gravity = cam.estimate_gravity(0.5)
    with open(args.record + ".meta.json", "w") as f:
        json.dump({"camera": info, "calibration": cam.calibration().to_dict(), "gravity": gravity,
                   "config": cfg.to_dict(), "record": args.record, "codec": args.codec},
                  f, indent=2, default=str)
    args.codec = cam.start_recording(args.record, codec=args.codec) or args.codec
    print(f"Recording {info['resolution'][0]}x{info['resolution'][1]} @ {info['fps']:.0f} fps to "
          f"{args.record} ({args.codec}). Ctrl+C to stop.")
    n, drops0, t_last = 0, cam.dropped_frames(), time.monotonic()
    ts = deque(maxlen=240)
    if args.frame_log:
        os.makedirs(os.path.dirname(os.path.abspath(args.frame_log)), exist_ok=True)
    frame_log = open(args.frame_log, 'w', newline='') if args.frame_log else None
    writer = csv.writer(frame_log) if frame_log else None
    if writer:
        writer.writerow(['frame_id', 'ts_ns_image'])
    try:
        while True:
            t = cam.grab_timestamp_only()
            if t is None:
                break
            n += 1
            if writer:
                writer.writerow([n, t])
            ts.append(t)
            if not args.quiet and time.monotonic() - t_last >= 1.0:
                t_last = time.monotonic()
                fps = (len(ts) - 1) / ((ts[-1] - ts[0]) / 1e9) if len(ts) > 1 else 0.0
                print(f"recorded {n} frames | fps {fps:6.1f} | dropped {cam.dropped_frames() - drops0}")
            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        dropped = cam.dropped_frames() - drops0
        cam.close()                     # also finalises the recording
        if frame_log:
            frame_log.close()
    print(f"Saved {n} frames to {args.record} (dropped {dropped})")
    return 0


def main() -> int:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    if args.save_config:
        save_config(cfg, args.save_config)
        print(f"Saved config to {args.save_config}")

    if args.svo and args.svo_manifest:
        raise ValueError('Use --svo or --svo-manifest, not both')
    if args.svo_manifest:
        from svo_sequence import SvoSequence
        cam = SvoSequence(cfg.camera, args.svo_manifest, ZedCamera)
        args.svo = args.svo_manifest
    else:
        cam = ZedCamera(cfg.camera, svo_path=args.svo)
    try:
        cam.open()
    except CameraError as e:
        print(f"[FAIL] {e}")
        return 1

    if args.record_only:
        if args.record_dir and not args.svo:
            from rolling_record import record_segments
            return record_segments(cam, cfg, args.record_dir, codec=args.codec)
        if not args.record or args.svo:
            print("[FAIL] --record-only needs --record and a live camera")
            cam.close()
            return 1
        return record_only(cam, cfg, args)

    publisher = jsonl = frame_log = None
    n_frames = n_published = 0
    labels = (list(cfg.markers.hues) if cfg.markers.layout == "colors"
              else band_labels(cfg.markers.layout, cfg.markers.n_bands))
    hits = {m: 0 for m in labels}
    try:
        info = cam.info()
        if args.frame_log:
            os.makedirs(os.path.dirname(os.path.abspath(args.frame_log)), exist_ok=True)
            frame_log = open(args.frame_log, 'w', newline='')
            frame_writer = csv.writer(frame_log)
            frame_writer.writerow(['frame_id', 'ts_ns_image', 'left_candidates',
                                   'right_candidates', 'accepted_3d', 'marker_ids'])
        calib = cam.calibration()
        print(f"Camera: {info['model']} S/N {info['serial_number']} | "
              f"{info['resolution'][0]}x{info['resolution'][1]} @ {info['fps']:.0f} fps | "
              f"source={info['source']} | 3D from {args.depth_source}")
        if not args.svo:
            print(f"Exposure/gain: {cam.read_settings()}")
        if not args.quiet:
            print_depth_budget(calib, distances=(2.0, 3.0, 4.0))

        gravity = cam.estimate_gravity(0.5) if not args.svo else None
        if gravity is None and args.svo and os.path.exists(args.svo + ".meta.json"):
            with open(args.svo + ".meta.json") as f:       # written by --record-only
                gravity = json.load(f).get("gravity")

        if cfg.output.zmq_bind:
            publisher = FramePublisher(cfg.output.zmq_bind)
            print(f"Publishing on {cfg.output.zmq_bind} (PUSH)")
        if cfg.output.jsonl_path:
            os.makedirs(os.path.dirname(os.path.abspath(cfg.output.jsonl_path)), exist_ok=True)
            jsonl = JsonlWriter(cfg.output.jsonl_path)
            with open(cfg.output.jsonl_path + ".meta.json", "w") as f:
                json.dump({"camera": info, "calibration": calib.to_dict(), "gravity": gravity,
                           "config": cfg.to_dict(), "depth_source": args.depth_source,
                           "svo": args.svo, "record": args.record}, f, indent=2, default=str)
            print(f"Logging payloads to {cfg.output.jsonl_path}")

        if args.record:
            if args.svo:
                print("[WARN] --record is ignored when replaying an SVO")
            else:
                os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
                args.codec = cam.start_recording(args.record, codec=args.codec) or args.codec
                print(f"Recording to {args.record} ({args.codec})")

        det_left = ColorMarkerDetector(cfg.markers)
        det_right = ColorMarkerDetector(cfg.markers)
        labeler = None
        if cfg.markers.layout != "colors":
            labeler = BandLabeler(labels, cfg.markers.band_s_m, gravity_in_camera(gravity),
                                  cfg.markers.label_gate_m)
            print(f"Markers: {cfg.markers.layout} of {cfg.markers.color_id} -> {', '.join(labels)}"
                  + ("" if cfg.markers.band_s_m else "  (no band_s_m: labels from tracking + gravity)"))
        period_s = 1.0 / max(1.0, info["fps"])
        video = None
        if args.video:
            from swing_video import SwingVideo, annotate
            video = SwingVideo(args.video, fps_out=30.0)
        video_t0 = None
        proc_ms = deque(maxlen=240)
        ts_hist = deque(maxlen=240)
        drops_start = cam.dropped_frames()
        last_report = time.monotonic()
        print("Running. Ctrl+C (or q in the preview) to stop.")

        while True:
            frame = cam.grab()
            if frame is None:
                print("End of SVO.")
                break
            t0 = time.perf_counter()
            n_frames += 1
            ts_hist.append(frame.ts_ns)

            left_dets, right_dets, points = detect_points(
                frame, cfg, calib, det_left, det_right, labeler, args.depth_source)
            if frame_log:
                frame_writer.writerow([frame.frame_id, frame.ts_ns, len(left_dets), len(right_dets),
                                       len(points), '|'.join(sorted(points))])

            for m in points:
                hits[m] += 1
            if video is not None:
                if video_t0 is None:
                    video_t0 = frame.ts_ns
                video.write(annotate(frame.left, points, (frame.ts_ns - video_t0) * 1e-9))

            if len(points) >= cfg.output.min_points_to_publish:
                payload = build_frame_payload(cfg.output.camera_id, frame.frame_id, frame.ts_ns, points,
                                              extra={"depth_source": args.depth_source})
                if publisher:
                    publisher.publish(payload)
                if jsonl:
                    jsonl.write(payload)
                n_published += 1

            proc_ms.append((time.perf_counter() - t0) * 1e3)

            if args.preview:
                vis_l, vis_r = frame.left.copy(), frame.right.copy()
                draw_detections(vis_l, left_dets)
                draw_detections(vis_r, right_dets)
                for m, p in points.items():
                    u, v = p["uv_left"]
                    cv.putText(vis_l, f"z={p['xyz'][2]:.2f}m", (int(u) + 6, int(v) + 12),
                               cv.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv.LINE_AA)
                vis = np.hstack([vis_l, vis_r])
                cv.putText(vis, f"frame {frame.frame_id}  proc {np.mean(proc_ms):.1f} ms  "
                                f"markers {len(points)}", (10, 20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv.LINE_AA)
                cv.imshow("track_bat  (left | right)", vis)
                if (cv.waitKey(1) & 0xFF) in (27, ord("q")):
                    break

            now = time.monotonic()
            if not args.quiet and now - last_report >= 1.0:
                last_report = now
                fps = 0.0
                if len(ts_hist) > 1:
                    fps = (len(ts_hist) - 1) / ((ts_hist[-1] - ts_hist[0]) / 1e9)
                mean_proc = float(np.mean(proc_ms))
                msg = (f"fps {fps:6.1f} | proc {mean_proc:5.1f} ms | "
                       f"dropped {cam.dropped_frames() - drops_start} | published {n_published}")
                if publisher:
                    msg += f" (zmq sent {publisher.sent}, no-consumer drops {publisher.dropped})"
                print(msg)
                if not args.svo and not args.preview and mean_proc > period_s * 1e3:
                    print(f"  [WARN] processing ({mean_proc:.1f} ms) is slower than the frame "
                          f"period ({period_s * 1e3:.1f} ms); record first and process the SVO.")

            if args.max_frames and n_frames >= args.max_frames:
                break

    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        if 'video' in locals() and video is not None:
            try:
                saved = video.close()
                if saved:
                    print(f"Saved swing video {saved} ({video.frames} frames)")
            except Exception as e:                     # never lose the detection results over video
                print(f"[WARN] swing video not saved: {e}")
        if publisher:
            publisher.close()
        if jsonl:
            jsonl.close()
        if frame_log:
            frame_log.close()
        if args.preview:
            cv.destroyAllWindows()

    if n_frames:
        print(f"\nFrames: {n_frames} | published: {n_published}")
        for m, h in hits.items():
            print(f"  {m:12s} 3D fixes: {h:6d} ({100.0 * h / n_frames:5.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

