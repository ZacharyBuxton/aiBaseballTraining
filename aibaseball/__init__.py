"""
aibaseball -- AI Baseball Training fusion, analysis and rendering package.

Pipeline (see README.md for the full picture):

    Cameras/track_bat.py  --ZMQ :5557 / JSONL-->  aibaseball.camera_io   (bat knob + axis, 120 Hz)
    aibaseball.imu.reader      --ZMQ :5558 / CSV  -->  aibaseball.imu_io      (wrist gyro/accel, 400 Hz)
                                                       |
                         aibaseball.sync      clock mapping + cross-correlation offset
                         aibaseball.calib     IMU-to-world alignment + grip axis (self-calibrating)
                         aibaseball.ekf       quaternion MEKF (gyro predict, gravity + camera-axis update)
                         aibaseball.trajectory knob spline + fused axis -> bat points at 400 Hz
                         aibaseball.swing     swing detection / contact estimate
                         aibaseball.metrics   bat speed, attack angle, time to contact, ...
                         aibaseball.coaching  rule-based notes (LLM hook for later)
                         aibaseball.render    matplotlib 3D replay window

Quaternions are always scalar-first [w, x, y, z] and Hamilton convention.
"""

__version__ = "1.0.0"
