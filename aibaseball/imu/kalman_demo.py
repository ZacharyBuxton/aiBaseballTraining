"""
kalman_demo.py -- capstone demo: record 10 s of wrist-IMU data, then plot raw vs Kalman-smoothed.

    python -m aibaseball.imu.kalman_demo --port /dev/ttyUSB0
    python -m aibaseball.imu.kalman_demo --port auto --seconds 10 --q 8000 --r 400

Reuses aibaseball.imu.reader (serial port, 30-byte frame parser, resync on bad bytes, CSV writer).
Writes reports/imu_demo_<time>/raw.csv, raw.png and kalman.png. Needs numpy + matplotlib (+ the
pyserial the reader already uses).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from ..config import ImuConfig
from .reader import CsvSink, list_ports, run_serial


def kalman_1d(t, z, q, r):
    """Constant-value (random-walk) Kalman filter.

    Model: x_k = x_(k-1) + w,  w ~ N(0, q*dt)    measured: z_k = x_k + v,  v ~ N(0, r)

    q  process noise, (deg/s)^2 per second: how fast the true |w| is allowed to change.
       Bigger q -> follows quick moves, less smoothing. Smaller q -> smoother, but lags.
    r  measurement noise, (deg/s)^2: how jittery one sample is. Measure it: hold the sensor
       still, r ~ (std of |w|)^2. Bigger r -> trusts samples less -> smoother.
    Only the ratio q/r matters. q=8000, r=400 at 400 Hz gives gain ~0.2, roughly a 13 Hz low-pass.
    dt comes from the device clock, so a dropped frame just means a longer prediction step.
    """
    x, p = z[0], r
    out = np.empty_like(z)
    for k in range(len(z)):
        if k:
            p += q * (t[k] - t[k - 1])          # predict: uncertainty grows with elapsed time
        g = p / (p + r)                         # Kalman gain
        x += g * (z[k] - x)                     # update with the new sample
        p *= 1 - g
        out[k] = x
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record IMU, plot raw vs Kalman-filtered |gyro|")
    ap.add_argument("--port", default="/dev/ttyUSB0", help="serial port, or 'auto' (default /dev/ttyUSB0)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--q", type=float, default=8000.0, help="process noise, (deg/s)^2/s")
    ap.add_argument("--r", type=float, default=400.0, help="measurement noise, (deg/s)^2")
    ap.add_argument("--out", default=os.path.join("reports", time.strftime("imu_demo_%Y%m%d_%H%M%S")))
    ap.add_argument("--no-show", action="store_true", help="save PNGs only")
    a = ap.parse_args(argv)

    cfg = ImuConfig(port=None if a.port == "auto" else a.port, baud=a.baud)
    if cfg.port and not os.path.exists(cfg.port) and not cfg.port.upper().startswith("COM"):
        ports = [p.device for p in list_ports()]
        sys.exit(f"Port {cfg.port} not found. Available: {', '.join(ports) or 'none'}\n"
                 f"Plug in the receiver, or run: python -m aibaseball.imu.reader --list-ports")
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "raw.csv")

    for k in (3, 2, 1):
        print(f"Starting in {k}...", flush=True)
        time.sleep(1)
    print(f"GO - move/shake the sensor for {a.seconds:g} s")

    samples, t0, shown = [], time.time(), [int(a.seconds) + 1]

    def on_sample(s):
        samples.append((s.tx_us, *s.gyro))
        left = int(a.seconds - (time.time() - t0)) + 1
        if left < shown[0]:
            shown[0] = left
            print(f"  {left} s left  ({len(samples)} samples)", flush=True)

    try:
        stats = run_serial(cfg, [CsvSink(csv_path, cfg)], duration_s=a.seconds, quiet=True,
                           on_sample=on_sample)
    except Exception as e:                      # serial.SerialException: busy, unplugged, no permission
        sys.exit(f"Serial error on {cfg.port or 'auto'}: {e}\n"
                 "Permission denied? sudo usermod -aG dialout $USER, then log out and back in.")
    if len(samples) < 10:
        sys.exit(f"Only {len(samples)} samples received. Is the wrist IMU powered and paired?")

    d = np.array(samples, float)
    tx = d[:, 0]
    tx = tx + 2.0 ** 32 * np.concatenate([[0], np.cumsum(np.diff(tx) < -2.0 ** 31)])  # uint32 us wrap
    t = (tx - tx[0]) * 1e-6
    w = np.degrees(np.linalg.norm(d[:, 1:4], axis=1))     # |gyro|, deg/s
    dt = np.diff(t)
    nominal = np.median(dt)
    dropped = int(np.sum(np.round(dt[dt > 1.5 * nominal] / nominal) - 1))
    print(f"\n{len(t)} samples in {stats['seconds']:.2f} s = {stats['rate_hz']:.0f} Hz on {stats['port']}"
          f"  (device rate {1 / nominal:.0f} Hz, ~{dropped} dropped frames, "
          f"{stats['skipped_bytes']} bad bytes skipped)\nRaw CSV: {csv_path}")

    smooth = kalman_1d(t, w, a.q, a.r)

    import matplotlib
    if a.no_show or (sys.platform.startswith("linux") and not (os.environ.get("DISPLAY")
                                                                or os.environ.get("WAYLAND_DISPLAY"))):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    for name, title in (("raw", "Raw gyro magnitude (unfiltered)"),
                        ("kalman", f"Kalman-filtered gyro magnitude (q={a.q:g}, r={a.r:g})")):
        fig, ax = plt.subplots(figsize=(10, 4))
        if name == "raw":
            ax.plot(t, w, lw=0.8, color="#E0218A")
        else:
            ax.plot(t, w, lw=0.8, color="#E0218A", alpha=0.25, label="raw")
            ax.plot(t, smooth, lw=1.8, color="#00205B", label="Kalman")
            ax.legend(loc="upper right")
        ax.set(title=title, xlabel="Time (s)", ylabel="|ω| (deg/s)", xlim=(0, t[-1]))
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = os.path.join(a.out, name + ".png")
        fig.savefig(path, dpi=150)
        print(f"Saved {path}")
        figs.append(fig)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
