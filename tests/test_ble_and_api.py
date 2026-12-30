import io
import struct
import time
from types import SimpleNamespace
import unittest
from pathlib import Path

from PIL import Image

from imu_bridge import ImuBridge, PACKET, SERVICE_UUID, classify_ble_error, signal_quality_from_rssi
from imu_units import sample_features
from pose_platform import PoseEngine


class BleBridgeTests(unittest.TestCase):
    def test_signal_quality_and_error_classification(self):
        self.assertEqual(signal_quality_from_rssi(-55), "excellent")
        self.assertEqual(signal_quality_from_rssi(-68), "good")
        self.assertEqual(signal_quality_from_rssi(-80), "fair")
        self.assertEqual(signal_quality_from_rssi(-92), "weak")
        self.assertEqual(signal_quality_from_rssi(None), "unknown")

        code, msg = classify_ble_error(RuntimeError("Bluetooth radio is powered off"))
        self.assertEqual(code, "BLUETOOTH_OFF")
        self.assertIn("蓝牙", msg)

        code2, _ = classify_ble_error(TimeoutError("connect timeout"))
        self.assertEqual(code2, "CONNECT_TIMEOUT")

    def test_dynamic_discovery_and_sorting(self):
        bridge = ImuBridge()
        dev1 = SimpleNamespace(address="AA:BB:CC:DD:EE:01", name="Badminton-IMU-01")
        dev2 = SimpleNamespace(address="AA:BB:CC:DD:EE:02", name="Badminton-IMU-02")
        bridge._upsert_discovered_device(dev1, "Badminton-IMU-01", -68, True)
        bridge._upsert_discovered_device(dev2, "Badminton-IMU-02", -54, True)

        listing = bridge.list_devices()
        ids = [d["id"] for d in listing["devices"]]
        self.assertIn("01", ids)
        self.assertIn("02", ids)
        # Stronger RSSI (-54 dBm) should sort ahead of -68 dBm when neither is selected
        self.assertEqual(ids[0], "02")
        self.assertEqual(listing["devices"][0]["signalQuality"], "excellent")

    def test_packet_parsing_gaps_tare_and_reset(self):
        bridge = ImuBridge()
        state = bridge._devices["01"]
        state.status = "connected"
        bridge._selected = "01"

        # Send 10 packets with constant gyro bias (131 counts = 1 deg/s on gx) and a gap of 2 packets
        seqs = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]
        for idx, seq in enumerate(seqs):
            raw = PACKET.pack(1, 0, seq, 1000 + idx * 20, 0, 0, 16384, 131, -131, 0)
            bridge._handle_packet(state, raw)
            time.sleep(0.01)

        pub = state.public()
        self.assertEqual(pub["packets"], 10)
        self.assertEqual(pub["gaps"], 2)
        self.assertAlmostEqual(pub["lossRate"], round((2 / 12) * 100, 2))
        self.assertGreater(pub["sampleRateHz"], 0)
        self.assertAlmostEqual(pub["peakAccelG"], 1.0, places=2)
        self.assertFalse(pub["calibrated"])

        # Software gyro tare calibration should zero out the steady bias
        bridge.calibrate(reset=False)
        self.assertTrue(state.public()["calibrated"])
        raw_after = PACKET.pack(1, 0, 12, 1300, 0, 0, 16384, 131, -131, 0)
        bridge._handle_packet(state, raw_after)
        self.assertAlmostEqual(state.sample["gx"], 0.0, places=1)
        self.assertAlmostEqual(state.sample["gy"], 0.0, places=1)
        original = bridge.list_devices(after=10)["samples"][-1]
        self.assertEqual(original["deviceId"], "01")
        self.assertEqual(original["raw"], [0, 0, 16384, 131, -131, 0])

        # Clear calibration & reset stats
        bridge.calibrate(reset=True)
        self.assertFalse(state.public()["calibrated"])
        bridge.reset_stats()
        self.assertEqual(state.packets, 0)
        self.assertEqual(state.gaps, 0)

    def test_scan_blocked_during_active_link(self):
        bridge = ImuBridge()
        bridge._selected = "01"
        bridge._devices["01"].status = "connected"
        with self.assertRaises(RuntimeError) as ctx:
            bridge.scan(timeout=2.0)
        self.assertIn("已暂停扫描", str(ctx.exception))

    def test_imu_advertisement_matching(self):
        self.assertTrue(ImuBridge._is_imu_advertisement("Badminton-IMU-03", []))
        self.assertTrue(ImuBridge._is_imu_advertisement("CustomTag", [SERVICE_UUID.upper()]))
        self.assertFalse(ImuBridge._is_imu_advertisement("RandomHeadphones", []))

    def test_sample_features_gyro_offset(self):
        features = sample_features([0, 0, 16384, 262, -131, 0], gyro_offset=(131, -131, 0))
        self.assertEqual(features["gx"], 131)
        self.assertEqual(features["gy"], 0)
        self.assertAlmostEqual(features["accel_magnitude_g"], 1.0, places=3)
        self.assertAlmostEqual(features["gyro_magnitude_dps"], 1.0, places=1)


class BinaryPoseTests(unittest.TestCase):
    def test_infer_bytes_invalid_payload(self):
        engine = PoseEngine(Path("missing-models"))
        with self.assertRaises(ValueError):
            engine.infer_bytes(b"not-a-jpeg", 0.25, 640)
        with self.assertRaises(ValueError):
            engine.infer_bytes(b"", 0.25, 640)

    def test_infer_bytes_valid_jpeg(self):
        if not Path("models/yolo11n-pose.pt").exists():
            self.skipTest("local weights unavailable")
        sample = Path(".venv-python/Lib/site-packages/ultralytics/assets/bus.jpg")
        if not sample.exists():
            self.skipTest("Ultralytics bus sample unavailable")
        buf = io.BytesIO()
        Image.open(sample).convert("RGB").save(buf, format="JPEG", quality=82)
        engine = PoseEngine(Path("models"))
        result = engine.infer_bytes(buf.getvalue(), 0.25, 640)
        self.assertTrue(result["detected"])
        self.assertGreaterEqual(len(result["points"]), 2)


if __name__ == "__main__":
    unittest.main()
