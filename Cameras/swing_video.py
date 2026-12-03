"""
swing_video.py -- write the swing's left-camera video with the tracking drawn on it.

Used by track_bat.py --video during offline detection, so every saved swing gets a short clip the
web app shows under "View swing". The clip is encoded for browsers (H.264 MP4 through ffmpeg when
available; OpenCV fallbacks) and played back slowed down (120 FPS capture -> 30 FPS playback).
"""

from __future__ import annotations

import os
import shutil
import subprocess

import cv2 as cv
import numpy as np

PINK = (142, 55, 242)          # BGR of the tape pink used in the web replay
NAVY = (91, 32, 0)


def annotate(bgr, points, t_s, n_candidates=0):
    """Overlay the labelled bands, the fitted bat line and a small status strip."""
    img = bgr.copy()
    uv = {m: tuple(int(round(c)) for c in p["uv_left"]) for m, p in points.items() if "uv_left" in p}
    if len(uv) >= 2:
        ordered = [uv[m] for m in sorted(uv)]
        cv.line(img, ordered[0], ordered[-1], (255, 255, 255), 2, cv.LINE_AA)
    for m, (u, v) in uv.items():
        cv.circle(img, (u, v), 9, PINK, 2, cv.LINE_AA)
        cv.circle(img, (u, v), 3, PINK, -1, cv.LINE_AA)
        cv.putText(img, m.replace("pink_", ""), (u + 11, v - 9), cv.FONT_HERSHEY_SIMPLEX, .5,
                   (255, 255, 255), 2, cv.LINE_AA)
    h, w = img.shape[:2]
    strip = img[h - 30:h].astype(np.float32) * .35
    img[h - 30:h] = strip.astype(np.uint8)
    status = f"t = {t_s:6.3f} s    bands tracked: {len(uv)}" + ("" if uv else "   (lost)")
    cv.putText(img, status, (10, h - 10), cv.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv.LINE_AA)
    return img


class SwingVideo:
    """Frame sink: ffmpeg/libx264 MP4 if ffmpeg exists, else OpenCV (avc1 MP4, then VP8 WebM)."""

    def __init__(self, path, fps_out=30.0, max_width=960):
        self.path, self.fps, self.max_width = path, fps_out, max_width
        self.proc = self.cv = None
        self.size = None
        self.frames = 0

    def _open(self, w, h):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        s = min(1.0, self.max_width / w)
        self.size = (int(w * s) // 2 * 2, int(h * s) // 2 * 2)
        ff = shutil.which("ffmpeg")
        if ff:
            self.proc = subprocess.Popen(
                [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", "%dx%d" % self.size, "-r", str(self.fps), "-i", "-", "-an",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)
            return
        for fourcc, ext in (("avc1", ".mp4"), ("VP80", ".webm")):
            path = os.path.splitext(self.path)[0] + ext
            vw = cv.VideoWriter(path, cv.VideoWriter_fourcc(*fourcc), self.fps, self.size)
            if vw.isOpened():
                self.cv, self.path = vw, path
                return
        raise RuntimeError("No video encoder available (install ffmpeg)")

    def write(self, bgr):
        if self.size is None:
            self._open(bgr.shape[1], bgr.shape[0])
        if (bgr.shape[1], bgr.shape[0]) != self.size:
            bgr = cv.resize(bgr, self.size, interpolation=cv.INTER_AREA)
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(bgr).tobytes())
        else:
            self.cv.write(bgr)
        self.frames += 1

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait(timeout=120)
        elif self.cv:
            self.cv.release()
        return self.path if self.frames else None
