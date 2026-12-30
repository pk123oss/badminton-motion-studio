import json
import tempfile
import time
import unittest
from pathlib import Path

from action_pipeline import (
    ActionModelManager,
    DatasetStore,
    FUSION_DIM,
    IMU_DIM,
    POSE_DIM,
    extract_sequence_features,
)


def _mock_pose_frames(wrist_y_offset: float):
    frames = []
    for i in range(6):
        frames.append({
            "tMs": i * 50,
            "firstPerson": [
                {"name": "left_shoulder", "x": 200, "y": 200, "confidence": 0.9},
                {"name": "right_shoulder", "x": 300, "y": 200, "confidence": 0.9},
                {"name": "left_elbow", "x": 180, "y": 260, "confidence": 0.9},
                {"name": "right_elbow", "x": 340, "y": 160 + wrist_y_offset * 0.4, "confidence": 0.9},
                {"name": "left_wrist", "x": 170, "y": 310, "confidence": 0.9},
                {"name": "right_wrist", "x": 360, "y": 100 + wrist_y_offset + i * 5, "confidence": 0.9},
                {"name": "left_hip", "x": 210, "y": 360, "confidence": 0.9},
                {"name": "right_hip", "x": 290, "y": 360, "confidence": 0.9},
                {"name": "left_knee", "x": 210, "y": 460, "confidence": 0.9},
                {"name": "right_knee", "x": 295, "y": 450, "confidence": 0.9},
                {"name": "left_ankle", "x": 210, "y": 560, "confidence": 0.9},
                {"name": "right_ankle", "x": 295, "y": 555, "confidence": 0.9},
            ],
        })
    return frames


def _mock_imu_samples(accel_g: float, gyro_dps: float):
    return [
        {
            "tMs": i * 20,
            "a": [0.0, accel_g * 9.80665, 9.80665],
            "g": [0.0, 0.0, gyro_dps * 3.14159 / 180.0],
            "aMagG": accel_g,
            "gMagDps": gyro_dps,
        }
        for i in range(12)
    ]


class ActionPipelineTests(unittest.TestCase):
    def test_independent_training_activation_reload_and_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = DatasetStore(root / "dataset")
            mgr = ActionModelManager(root / "actions", ds)
            pose = _mock_pose_frames(-30)
            imu = _mock_imu_samples(3.6, 820)
            for i in range(3):
                ds.add_sample("smash", "杀球", _mock_pose_frames(-30 - i), [], 1)
                ds.add_sample("drop", "吊球", [], _mock_imu_samples(1.1 + i * 0.1, 100), 1)
            self.assertFalse(any(s["readiness"]["ready"] for s in ds.summary()["trainingByModality"].values()))
            for i in range(3):
                ds.add_sample("drop", "吊球", _mock_pose_frames(110 + i), [], 1)
                ds.add_sample("smash", "杀球", [], _mock_imu_samples(3.6 + i * 0.1, 820), 1)
            groups = ds.summary()["trainingByModality"]
            self.assertTrue(groups["imu"]["readiness"]["ready"] and groups["pose"]["readiness"]["ready"])
            self.assertFalse(groups["fusion"]["readiness"]["ready"])
            self.assertEqual(ds.load_training_rows("fusion"), [])
            with self.assertRaises(ValueError):
                mgr.start_training(modality="fusion")
            ids = {}
            for mode in ("pose", "imu"):
                mgr.start_training(modality=mode, epochs=10, hidden_dim=32)
                mgr._train_thread.join(timeout=20)
                st = mgr.training_status()
                self.assertEqual(st["status"], "completed", st.get("error"))
                ids[mode] = st["modelId"]
                self.assertEqual(mgr.list_models()["models"][0]["sampleCount"], 6)
                self.assertEqual(mgr.list_models()["activeIds"], ids)
            mgr = ActionModelManager(root / "actions", ds)
            self.assertEqual(mgr.list_models()["activeIds"], ids)
            self.assertEqual(mgr.predict(pose, [], "pose")["modelId"], ids["pose"])
            self.assertEqual(mgr.predict([], imu, "imu")["modelId"], ids["imu"])
            self.assertEqual(mgr.predict([], imu, "pose")["mode"], "missing_input")
            self.assertEqual(mgr.predict(pose, [], "imu")["mode"], "missing_input")
            self.assertEqual(mgr.predict(pose, imu, "fusion")["mode"], "no_model")
            self.assertEqual(mgr.activate_model(ids["pose"])["activeIds"], ids)
            self.assertEqual(mgr.predict(pose, [])["modelId"], ids["pose"])
            mgr.delete_model(ids["pose"])
            self.assertEqual(mgr.list_models()["activeIds"], {"imu": ids["imu"]})
            self.assertEqual(mgr.predict([], imu, "imu")["modelId"], ids["imu"])
            # Loading a registry written before per-model activation remains supported.
            legacy = json.loads(mgr.registry_path.read_text(encoding="utf-8"))
            legacy.pop("activeIds")
            mgr.registry_path.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(ActionModelManager(root / "actions", ds).predict([], imu)["modelId"], ids["imu"])

    def test_feature_dimensions(self):
        pose = _mock_pose_frames(0.0)
        imu = _mock_imu_samples(2.2, 420.0)
        self.assertEqual(extract_sequence_features(pose, imu, "pose").shape, (POSE_DIM,))
        self.assertEqual(extract_sequence_features(pose, imu, "imu").shape, (IMU_DIM,))
        self.assertEqual(extract_sequence_features(pose, imu, "fusion").shape, (FUSION_DIM,))

    def test_end_to_end_collect_train_and_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = DatasetStore(root / "dataset")
            mgr = ActionModelManager(root / "actions", ds)

            # Empty state prediction returns no_model cleanly
            empty_pred = mgr.predict(_mock_pose_frames(0.0), _mock_imu_samples(1.0, 50.0))
            self.assertEqual(empty_pred["mode"], "no_model")
            self.assertFalse(empty_pred["ready"])

            # Collect 3 'smash' and 3 'drop' distinct multimodal samples
            for i in range(3):
                ds.add_sample("smash", "杀球", _mock_pose_frames(-30.0 - i), _mock_imu_samples(3.6 + i * 0.1, 820.0), 1.2)
                ds.add_sample("drop", "吊球/放网", _mock_pose_frames(110.0 + i), _mock_imu_samples(1.1 + i * 0.05, 110.0), 1.4)

            summary = ds.summary()
            self.assertEqual(summary["total"], 6)
            self.assertEqual(summary["distinctClasses"], 2)
            self.assertTrue(summary["readiness"]["ready"])

            # Train real PyTorch classifier
            mgr.start_training(model_name="unit-test-net", modality="fusion", epochs=35, lr=0.01, hidden_dim=32)
            deadline = time.time() + 15.0
            while time.time() < deadline:
                st = mgr.training_status()
                if st["status"] in ("completed", "failed"):
                    break
                time.sleep(0.1)

            st = mgr.training_status()
            self.assertEqual(st["status"], "completed", st.get("error"))
            self.assertEqual(st["progress"], 100)
            self.assertGreaterEqual(st["trainAcc"], 80.0)

            models = mgr.list_models()
            self.assertEqual(len(models["models"]), 1)
            self.assertIsNotNone(models["activeModel"])

            # Verify live inference distinguishes smash vs drop
            pred_smash = mgr.predict(_mock_pose_frames(-32.0), _mock_imu_samples(3.7, 840.0))
            pred_drop = mgr.predict(_mock_pose_frames(112.0), _mock_imu_samples(1.1, 105.0))
            self.assertTrue(pred_smash["ready"])
            self.assertEqual(mgr.predict([], _mock_imu_samples(3.7, 840.0))["mode"], "missing_input")
            self.assertEqual(pred_smash["predictedLabel"], "smash")
            self.assertEqual(pred_drop["predictedLabel"], "drop")

            # Clean delete model
            mgr.delete_model(models["activeId"])
            self.assertEqual(len(mgr.list_models()["models"]), 0)


if __name__ == "__main__":
    unittest.main()
