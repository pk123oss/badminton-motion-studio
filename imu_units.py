"""Protocol v1: signed MPU6050 counts, +/-2 g and +/-250 deg/s."""

from math import hypot, radians

GRAVITY_M_S2 = 9.80665
ACCEL_LSB_PER_G = 16384.0
GYRO_LSB_PER_DPS = 131.0


def sample_features(axes, gyro_offset=None):
    ax, ay, az, gx, gy, gz = axes
    if gyro_offset is not None and len(gyro_offset) == 3:
        gx = gx - gyro_offset[0]
        gy = gy - gyro_offset[1]
        gz = gz - gyro_offset[2]

    raw = dict(zip(("ax", "ay", "az", "gx", "gy", "gz"), (ax, ay, az, gx, gy, gz)))
    accel_g = [v / ACCEL_LSB_PER_G for v in (ax, ay, az)]
    accel_ms2 = [v * GRAVITY_M_S2 / ACCEL_LSB_PER_G for v in (ax, ay, az)]
    gyro_dps = [v / GYRO_LSB_PER_DPS for v in (gx, gy, gz)]
    gyro_rads = [radians(v) for v in gyro_dps]

    return {
        **raw,
        "acceleration_m_s2": accel_ms2,
        "angular_velocity_rad_s": gyro_rads,
        "accel_magnitude_g": round(hypot(*accel_g), 3),
        "gyro_magnitude_dps": round(hypot(*gyro_dps), 1),
        "normalized": {key: value / 32768 for key, value in raw.items()},
    }
