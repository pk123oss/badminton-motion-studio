import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import local_runtime
from shuttle_detection import MODEL_NAME, ShuttleDetector, filter_candidates, find_weights


class ShuttleTests(unittest.TestCase):
    def test_local_weights_priority_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models, bundled = root / "models", root / "Good-Badminton-main"
            models.mkdir()
            (bundled / "weights").mkdir(parents=True)
            source = bundled / "weights" / MODEL_NAME
            source.touch()
            self.assertEqual(find_weights(models, bundled, None), source)
            local = models / MODEL_NAME
            local.touch()
            self.assertEqual(find_weights(models, bundled, None), local)
            custom = root / "custom.pt"
            self.assertEqual(find_weights(models, bundled, str(custom)), custom)

    def test_missing_model_does_not_trigger_download(self):
        detector = ShuttleDetector(Path("missing-models") / MODEL_NAME)
        self.assertFalse(detector.status()["available"])
        with self.assertRaisesRegex(RuntimeError, "未找到羽毛球权重"):
            detector.detect(np.zeros((360, 640, 3), dtype=np.uint8))
        self.assertIsNone(detector.model)

    def test_filters_unlikely_boxes_and_sorts_candidates(self):
        boxes = [
            [20, 30, 30, 38, 0.2, 0],
            [100, 90, 110, 100, 0.9, 0],
            [10, 10, 10, 14, 1, 0],  # zero width
            [10, 10, 100, 110, 1, 0],  # far too large
            [1, 1, 2, 15, 1, 0],  # line
            [1, 1, 8, 8, 0.1, 0],  # below threshold
            [641, 1, 646, 8, 1, 0],  # outside frame
            [float("nan"), 0, 4, 4, 0.8, 0],
        ]
        points = filter_candidates(boxes, 640, 360, 0.18)
        self.assertEqual([p["confidence"] for p in points], [0.9, 0.2])
        self.assertEqual((points[0]["x"], points[0]["y"]), (105, 95))
        self.assertEqual(filter_candidates(boxes, 640, 360, 0.95), [])

    def test_real_model_on_match_and_empty_frame(self):
        root = Path(__file__).resolve().parents[1]
        source = root / "Good-Badminton-main"
        weights = find_weights(root / "models", source, None)
        video = source / "videos" / "demo.mp4"
        if not weights.is_file() or not video.is_file():
            self.skipTest("optional local shuttlecock model and example required")
        detector = ShuttleDetector(weights)
        self.assertFalse(detector.status()["loaded"])
        cap = cv2.VideoCapture(str(video))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
            ok, frame = cap.read()
            self.assertTrue(ok)
        finally:
            cap.release()
        image = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        result = detector.detect(image)
        self.assertTrue(result["detected"])
        self.assertTrue(detector.status()["loaded"])
        best = result["candidates"][0]
        self.assertAlmostEqual(best["x"], 330, delta=10)
        self.assertAlmostEqual(best["y"], 130, delta=10)
        empty = detector.detect(np.zeros_like(image))
        self.assertFalse(empty["detected"])
        self.assertEqual(empty["candidates"], [])

    def test_launcher_passes_old_server_and_finds_updated_one(self):
        with patch.object(local_runtime.urllib.request, "urlopen") as open_url:
            response = open_url.return_value.__enter__.return_value
            response.status = 200
            response.read.side_effect = [b'{"ok": true, "shuttle": {}}', b'{"ok": true, "capabilities":{"rawCapture":true}}',
                                         b'{"ok":true,"capabilities":{"rawCapture":true,"browserCapture":true,"independentCapture":true}}']
            self.assertFalse(local_runtime._platform_alive(8000))
            self.assertFalse(local_runtime._platform_alive(8000))
            self.assertTrue(local_runtime._platform_alive(8001))
        with patch.object(local_runtime, "_port_open", side_effect=lambda port: port in (8000, 8001)), \
             patch.object(local_runtime, "_platform_alive", side_effect=lambda port: port == 8001):
            self.assertEqual(local_runtime.check_port_cli(8000), "ALIVE:8001")
            self.assertEqual(local_runtime.check_port_cli(8010), "FREE:8010")


if __name__ == "__main__":
    unittest.main()
