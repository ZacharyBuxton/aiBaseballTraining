"""Live IMU health for the web page: is the sensor actually sending, how fast, with what gaps."""
import os
import re
import time
from collections import deque


class ImuHealth:
    """Fed every IMU row as it is read. A connected receiver alone is not proof of data."""

    def __init__(self, nominal_hz=400.0, log_path=None):
        self.nominal = float(nominal_hz)
        self.log_path = log_path
        self.reset()

    def reset(self):
        self.samples = 0
        self.gaps = 0
        self.largest_gap_ms = 0.0
        self.restarts = 0
        self.saturated = 0
        self.last_dev = None
        self.last_wall = None
        self.recent = deque(maxlen=2000)     # wall-clock arrival times, for the live rate

    def update(self, t_dev_s, gyro=None, accel=None):
        now = time.monotonic()
        self.samples += 1
        self.last_wall = now
        self.recent.append(now)
        if self.last_dev is not None:
            dt = t_dev_s - self.last_dev
            if dt < 0:
                self.restarts += 1
            elif dt > 0.01:
                self.gaps += 1
                self.largest_gap_ms = max(self.largest_gap_ms, dt * 1e3)
        self.last_dev = t_dev_s
        if accel is not None and max(abs(float(a)) for a in accel) > 300:      # ICM45686 clips at 32 g
            self.saturated += 1

    def _parser_line(self):
        """Last progress line from imu.log (rate, resyncs, skipped bytes, parser errors)."""
        if not self.log_path or not os.path.exists(self.log_path):
            return None
        try:
            with open(self.log_path, 'rb') as f:
                f.seek(max(0, os.path.getsize(self.log_path) - 4000))
                text = f.read().decode(errors='replace')
        except OSError:
            return None
        hits = re.findall(r'[^\r\n]*resyncs=[^\r\n]*', text)
        return hits[-1].strip() if hits else None

    def snapshot(self):
        now = time.monotonic()
        while self.recent and now - self.recent[0] > 2.0:
            self.recent.popleft()
        rate = len(self.recent) / 2.0
        age = None if self.last_wall is None else now - self.last_wall
        if self.samples == 0:
            state, text = 'none', 'IMU unavailable: no samples received yet'
        elif age > 1.0:
            state, text = 'stale', 'IMU stopped sending %.0f s ago' % age
        elif rate < 0.8 * self.nominal:
            state, text = 'slow', 'IMU slow: %.0f Hz (expected %.0f)' % (rate, self.nominal)
        else:
            state, text = 'ok', 'IMU OK: %.0f Hz' % rate
        return {'state': state, 'text': text, 'rate_hz': round(rate, 1),
                'last_sample_age_s': None if age is None else round(age, 2),
                'samples': self.samples, 'gaps_over_10ms': self.gaps,
                'largest_gap_ms': round(self.largest_gap_ms, 1), 'clock_restarts': self.restarts,
                'saturated_samples': self.saturated, 'parser': self._parser_line()}
