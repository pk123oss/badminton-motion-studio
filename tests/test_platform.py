import base64
import io
import unittest
from pathlib import Path

from PIL import Image

from pose_platform import PoseEngine
from system_metrics import read_system_metrics


class PlatformTests(unittest.TestCase):
    def test_no_model(self):
        self.assertFalse(PoseEngine(Path("missing-models")).status()["yoloAvailable"])

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            PoseEngine(Path("missing-models")).infer_base64("invalid", 0.25, 640)

    def test_system_metrics_shape(self):
        metrics = read_system_metrics()
        self.assertGreaterEqual(metrics["cpuPercent"], 0)
        self.assertGreater(metrics["memoryTotalMiB"], 0)
        self.assertIn("gpu", metrics)

    def test_pose_output_shape(self):
        if not Path("models/yolo11n-pose.pt").exists():
            self.skipTest("local weights unavailable")
        sample = Path(".venv-python/Lib/site-packages/ultralytics/assets/bus.jpg")
        if not sample.exists():
            self.skipTest("Ultralytics bus sample unavailable")
        buffer = io.BytesIO()
        Image.open(sample).convert("RGB").save(buffer, format="JPEG")
        engine = PoseEngine(Path("models"))
        result = engine.infer_base64(base64.b64encode(buffer.getvalue()).decode(), 0.25, 640)
        self.assertTrue(result["detected"])
        self.assertGreaterEqual(len(result["points"]), 2)
        self.assertTrue(all(len(person) == 17 for person in result["points"]))

    def test_all_available_pose_backends(self):
        sample = Path(".venv-python/Lib/site-packages/ultralytics/assets/bus.jpg")
        if not sample.exists():
            self.skipTest("Ultralytics bus sample unavailable")
        buffer = io.BytesIO()
        Image.open(sample).convert("RGB").save(buffer, format="JPEG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        engine = PoseEngine(Path("models"))
        expected = {"mp_pose": 33, "rtm_body26": 26, "rtm_wholebody133": 65}
        for backend, point_count in expected.items():
            if not engine.backends[backend]["available"]:
                self.skipTest(f"{backend} unavailable: {engine.backends[backend]['error']}")
            engine.select(backend)
            result = engine.infer_base64(encoded, 0.25, 640)
            self.assertEqual(len(result["keypointNames"]), point_count)
            self.assertEqual(len(result["skeleton"]) > 0, True)
            self.assertTrue(all(0 <= idx < point_count for link in result["skeleton"] for idx in link))
            self.assertTrue(all(len(person) == point_count for person in result["points"]))
            self.assertTrue(result["detected"])
        engine.select("mp_holistic")
        result = engine.infer_base64(encoded, 0.25, 640)
        self.assertGreaterEqual(len(result["keypointNames"]), 33)
        self.assertTrue(all(len(person) == len(result["keypointNames"]) for person in result["points"]))


if __name__ == "__main__":
    unittest.main()
