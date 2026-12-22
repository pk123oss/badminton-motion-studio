import math
import unittest

from imu_units import sample_features


class SensorUnits(unittest.TestCase):
    def test_stationary_and_rotation(self):
        sample = sample_features([0, 0, 16384, -131, 0, 0])
        self.assertEqual(sample['acceleration_m_s2'], [0, 0, 9.80665])
        self.assertAlmostEqual(sample['angular_velocity_rad_s'][0], -math.pi / 180)
        self.assertEqual(sample['az'], 16384)

    def test_signed_limits(self):
        sample = sample_features([-32768, 32767, 0, 0, 0, 0])
        self.assertEqual(sample['normalized']['ax'], -1)
        self.assertEqual(sample['normalized']['ay'], 32767 / 32768)
