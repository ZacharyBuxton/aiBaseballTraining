"""
imu_demo.py -- "Demonstrate IMU" page backend: stream the wrist IMU until Stop, keep |gyro| in memory.

Reuses the repo's frame parser (aibaseball.imu.frames.make_parser) and port auto-detect. Runs only
while swing capture is idle, so it never competes with the capture's IMU reader for the serial port.
Nothing is written to disk; the page does the Kalman filtering and plotting.
"""

from __future__ import annotations

import threading
import time

import numpy as np

MAX_SECONDS = 120.0              # safety cap: stop by itself after 2 minutes


class ImuDemo:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.thread = None
        self.t, self.w = [], []          # seconds since start, |gyro| deg/s
        self.error = ""
        self.port = ""
        self.started = 0.0
        self.stopped = 0.0

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, cfg, port=None):
        with self.lock:
            if self.running:
                return False, "Already recording."
            self.t, self.w, self.error, self.port = [], [], "", ""
            self.started, self.stopped = time.time(), 0.0
            self.stop_evt.clear()
            self.thread = threading.Thread(target=self._loop, args=(cfg, port), daemon=True)
            self.thread.start()
        return True, "Recording the IMU..."

    def stop(self):
        self.stop_evt.set()
        if self.thread:
            self.thread.join(timeout=3)

    def snapshot(self, since=0):
        with self.lock:
            since = max(0, min(int(since), len(self.t)))
            t, w = self.t[since:], self.w[since:]
            n = len(self.t)
            span = self.t[-1] if n else 0.0
        end = self.stopped or time.time()
        return {"running": self.running, "n": n, "since": since, "error": self.error, "port": self.port,
                "elapsed": round((end - self.started) if self.started else 0.0, 2),
                "rate": round((n - 1) / span, 1) if n > 1 and span > 0 else None,
                "t": [round(x, 4) for x in t], "w": [round(x, 1) for x in w]}

    def _loop(self, cfg, port):
        ser = None
        try:
            import serial
            from aibaseball.imu.frames import make_parser
            from aibaseball.imu.reader import autodetect_port
            port = port or cfg.port or autodetect_port()
            if not port:
                raise RuntimeError("No IMU receiver found. Plug in the 900 MHz receiver (USB) and try again.")
            self.port = port
            try:
                ser = serial.Serial(port, cfg.baud, timeout=0.05)
            except serial.SerialException as e:
                hint = (" Run: sudo usermod -aG dialout $USER, then log out and in."
                        if "ermission" in str(e) else "")
                raise RuntimeError(f"Could not open {port}: {e}.{hint}") from None
            ser.reset_input_buffer()
            parser = make_parser(cfg)
            last_tx = last_host = None
            clock = 0.0
            while not self.stop_evt.is_set() and time.time() - self.started < MAX_SECONDS:
                chunk = ser.read(max(ser.in_waiting, 1))
                if not chunk:
                    continue
                for s in parser.feed(chunk, time.time_ns()):
                    host = s.ts_ns_host * 1e-9
                    if last_tx is not None:
                        d = ((int(s.tx_us) - last_tx) % 2 ** 32) * 1e-6     # device clock, uint32 wrap
                        if not 0 < d < 1.0:                                  # restart/glitch: use host time
                            d = max(host - last_host, 0.0)
                        clock += d
                    last_tx, last_host = int(s.tx_us), host
                    g = np.asarray(s.gyro, float)
                    if not np.all(np.isfinite(g)):
                        continue
                    with self.lock:
                        self.t.append(clock)
                        self.w.append(float(np.degrees(np.sqrt(g @ g))))
            if not self.t and not self.error:
                self.error = f"No IMU data arrived on {port}. Is the wrist sensor on and paired?"
        except Exception as e:                   # surface every failure on the page, never crash the app
            self.error = str(e) or type(e).__name__
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
            self.stopped = time.time()


demo = ImuDemo()
