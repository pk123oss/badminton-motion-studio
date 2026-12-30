import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np

from action_pipeline import DatasetStore
from raw_capture import CaptureEnd, CaptureInfo, HEADER, Packet, RawCapture, folder_stem, read_imu, sampling_times


EPOCH = 1_790_000_000_000


def packet(n, offset):
    return Packet(
        sequence=n, timestamp=4000 + n * 20, time=EPOCH + offset,
        page_ms=EPOCH + offset + 7.5, gap=False,
        raw=(n, 0, 16384, 131, -131, 0), a=(0.1, 0, 9.80665), g=(0.0, -0.1, 0),
    )


def video_frame(pts_us, pixel_format=0, delay=0):
    # Asymmetric picture so an accidentally mirrored preview is distinguishable.
    image = np.full((48, 96, 3), 32, dtype=np.uint8)
    image[:, :32, :] = 220
    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
    fmt = ("yuv420p", "nv12", "bgra", "rgba")[pixel_format]
    pixels = frame.to_ndarray(format=fmt).tobytes()
    read = EPOCH + pts_us / 1000 + delay
    return HEADER.pack(9_000_000 + pts_us, read, 96, 48, pixel_format) + pixels, read + 3.75


class RawCaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "采集"
        self.pose_reader = Mock(return_value=[{"tMs": 0, "firstPerson": []}])
        self.store = DatasetStore(Path(tmp.name) / "dataset", capture_dir=self.root, pose_reader=self.pose_reader)

    def create(self, name="高远球", label="clear"):
        info = CaptureInfo(label=label, label_name=name, device="01", fps=30)
        capture = RawCapture(self.root, info)
        self.addCleanup(capture.close)
        return capture

    def save(self, name="高远球", label="clear", fmt=0):
        capture = self.create(name, label)
        for stamp, delay in [(0, 9), (33275, 1), (65912, 0), (119001, 3)]:
            capture.push(*video_frame(stamp, fmt, delay))
        packets = [packet(i, 20 * i + 2) for i in range(7)]
        packets.append(packets[-1].model_copy(update={"page_ms": EPOCH + 555}))
        end = CaptureEnd(packets=packets, frames=4)
        result = capture.finish(CaptureEnd.model_validate_json(end.model_dump_json()), self.store)
        capture.close()
        return result

    def read_csv(self, folder):
        with (folder / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_verified_vfr_original_direction_and_one_row_per_frame(self):
        meta = self.save()
        folder = self.root / "高远球001"
        self.assertEqual({p.name for p in folder.iterdir()}, {"video.mp4", "frames.csv"})
        rows = self.read_csv(folder)
        self.assertEqual(len(rows), meta["videoFramesCount"])
        self.assertEqual([int(r["frame_index"]) for r in rows], list(range(4)))
        self.assertEqual([float(r["video_pts_ms"]) for r in rows], [0, 33.275, 65.912, 119.001])
        with av.open(str(folder / "video.mp4")) as movie:
            self.assertEqual(len(movie.streams), 1)
            self.assertEqual(movie.streams.video[0].codec_context.name, "h264")
            frames = list(movie.decode(video=0))
            self.assertEqual(len(frames), len(rows))
            for frame, row in zip(frames, rows):
                self.assertAlmostEqual(frame.time * 1000, float(row["video_pts_ms"]), places=3)
                image = frame.to_ndarray(format="rgb24")
                self.assertEqual(image.shape, (48, 96, 3))
                self.assertGreater(image[24, 10, 0], 200)
                self.assertLess(image[24, 84, 0], 50)
        self.assertEqual([int(r["sequence"]) for r in rows], [0, 2, 3, 6])
        self.assertAlmostEqual(float(rows[1]["sync_delta_ms"]), 8.725, places=3)
        for row in rows:
            self.assertEqual(float(row["frame_transport_ms"]), 3.75)
            self.assertEqual(float(row["latency_ms"]), 7.5)
            self.assertEqual(row["gx"], "131")
            self.assertEqual(float(row["gx_rad_s"]), 0)
            self.assertEqual(int(row["packet_count"]), len(json.loads(row["packets_json"])))
        restored = list(read_imu(folder / "frames.csv", meta["frameOriginMs"]))
        self.assertEqual([p["sequence"] for p in restored], list(range(7)))
        self.assertEqual([p["tMs"] for p in restored], list(range(2, 123, 20)))

    def test_numbering_across_labels_and_restarts_and_retention(self):
        (self.root / ".pending-test991").mkdir(parents=True)
        first = self.save()
        self.assertTrue(self.store.delete_sample(first["id"]))
        self.assertTrue((self.root / "高远球001/video.mp4").is_file())
        self.store = DatasetStore(self.store.dir, capture_dir=self.root)
        self.assertEqual(self.save("杀球", "smash", 1)["rawFolder"], "杀球002")
        self.assertEqual(self.save("吊球/放网", "drop", 2)["rawFolder"], "吊球_放网003")
        self.assertEqual(self.save(fmt=3)["rawFolder"], "高远球004")
        self.assertNotIn("/", folder_stem("../a/b"))
        self.assertEqual(folder_stem("动作2"), "动作2-")

    def independent(self, mode):
        info = CaptureInfo(label="smash", label_name="杀球", modality=mode,
                           **({"fps": 30} if mode == "pose" else {"device": "01"}))
        recording = RawCapture(self.root, info)
        self.addCleanup(recording.close)
        if mode == "pose":
            for pts in [0, 33333, 68777]:
                recording.push(*video_frame(pts))
            end = CaptureEnd(frames=3)
        else:
            samples = [packet(i, 40 if i < 3 else 100) for i in range(6)]
            end = CaptureEnd(packets=samples + [samples[1]], started_at_ms=EPOCH,
                             stopped_at_ms=EPOCH + 65)
        return recording.finish(end, self.store)

    def test_independent_capture_files_and_offline_training_paths(self):
        with patch.dict("sys.modules", {"av": None}):
            imu = self.independent("imu")
        self.assertEqual(imu["rawFolder"], "杀球001")
        self.assertEqual(imu["videoFramesCount"], 0)
        self.assertEqual(imu["durationSec"], 0.065)
        self.assertNotIn("frameOriginMs", imu)
        path = self.store.capture_file(imu["id"], "imu.csv")
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertIsNone(self.store.capture_file(imu["id"], "video.mp4"))
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["sample_index"] for r in rows], ["0", "1", "2", "3"])
        self.assertTrue(all(r["latency_ms"] == "7.5" for r in rows))
        restored = list(read_imu(path, imu["imuOriginMs"]))
        self.assertEqual([r["tMs"] for r in restored], [0, 20, 40, 60])
        self.assertEqual(restored[3]["raw"], [3, 0, 16384, 131, -131, 0])
        self.assertEqual(restored[3]["g"], [0.0, -0.1, 0])
        video = self.independent("pose")
        self.assertEqual(video["rawFolder"], "杀球002")
        self.assertEqual(video["imuSamplesCount"], 0)
        self.assertNotIn("device", video)
        path = self.store.capture_file(video["id"], "video.mp4")
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertIsNone(self.store.capture_file(video["id"], "frames.csv"))
        with av.open(str(path)) as movie:
            self.assertEqual([round(f.time * 1e6) for f in movie.decode(video=0)], [0, 33333, 68777])
        self.assertEqual(self.store.load_training_rows("fusion"), [])
        self.assertEqual(self.save()["rawFolder"], "高远球003")
        self.store = DatasetStore(self.store.dir, capture_dir=self.root, pose_reader=self.pose_reader)
        summary = self.store.summary()
        self.assertEqual(summary["modalityCounts"], {"imu": 1, "pose": 1, "fusion": 1})
        self.assertEqual([d["total"] for d in summary["trainingByModality"].values()], [1, 2, 2])
        self.assertEqual([len(s["imu"]) for s in self.store.export_all()["samples"]], [7, 0, 4])
        with patch("action_pipeline._extract_pose_features", side_effect=AssertionError) as wrong:
            self.assertEqual([r[2].size for r in self.store.load_training_rows("imu")], [26, 26])
            wrong.assert_not_called()
            self.pose_reader.assert_not_called()
        with patch("raw_capture.read_imu", side_effect=AssertionError) as reader, \
                patch("action_pipeline._extract_imu_features", side_effect=AssertionError) as wrong:
            self.assertEqual([r[2].size for r in self.store.load_training_rows("pose")], [28, 28])
            reader.assert_not_called()
            wrong.assert_not_called()
        self.assertEqual([r[2].size for r in self.store.load_training_rows("fusion")], [54])

    def test_scoped_review_and_missing_sibling_do_not_discard_other_stream(self):
        paired = self.save()
        other = self.save()
        key = paired["id"]
        self.store.set_review(key, "exclude", "pose")
        fresh = DatasetStore(self.store.dir, capture_dir=self.root, pose_reader=self.pose_reader)
        for mode, count in (("pose", 1), ("imu", 2), ("fusion", 2)):
            self.assertEqual(len(fresh.training_candidates(mode)), count)
            self.assertEqual(fresh.summary()["trainingByModality"][mode]["trainingCounts"]["ready"], count)
        fresh.set_review(key, "auto", "pose")
        fresh.capture_file(key, "frames.csv").rename(self.root / "moved.csv")
        fresh.capture_file(other["id"], "video.mp4").rename(self.root / "moved.mp4")
        fresh = DatasetStore(self.store.dir, capture_dir=self.root, pose_reader=self.pose_reader)
        self.assertEqual(fresh.training_candidates("fusion"), [])
        self.assertEqual([r["id"] for r in fresh.training_candidates("pose")], [key])
        self.assertEqual([r["id"] for r in fresh.training_candidates("imu")], [other["id"]])
        self.assertEqual(len(fresh.load_training_rows("pose")), 1)
        self.assertEqual(len(fresh.load_training_rows("imu")), 1)

    def test_missing_or_unrequested_inputs_are_rejected(self):
        for mode in ("pose", "imu", "fusion"):
            with self.assertRaises(ValueError):
                CaptureInfo(label="clear", label_name="高远球", modality=mode)
        recording = RawCapture(self.root, CaptureInfo(label="clear", label_name="高远球",
                                                      modality="imu", device="01"))
        self.addCleanup(recording.close)
        with self.assertRaises(ValueError):
            recording.push(*video_frame(0))
        with self.assertRaises(ValueError):
            recording.finish(CaptureEnd(), self.store)
        with self.assertRaises(ValueError):
            recording.finish(CaptureEnd(packets=[packet(0, 3), packet(1, 23).model_copy(update={"protocol": 2})]), self.store)
        video = RawCapture(self.root, CaptureInfo(label="clear", label_name="高远球", modality="pose", fps=30))
        self.addCleanup(video.close)
        video.push(*video_frame(0))
        with self.assertRaises(ValueError):
            video.finish(CaptureEnd(frames=1, packets=[packet(0, 0)]), self.store)
        self.assertEqual(self.store.summary()["total"], 0)

    def test_only_train_with_visual_features_reads_pose(self):
        with patch("action_pipeline._extract_pose_features") as pose, patch("action_pipeline._extract_imu_features") as imu:
            self.save()
            pose.assert_not_called()
            imu.assert_not_called()
        self.assertEqual(self.store.summary()["samples"][0]["poseFramesCount"], 0)
        self.assertEqual(len(self.store.export_all()["samples"][0]["imu"]), 7)
        self.assertEqual(self.store.load_training_rows("imu")[0][2].shape, (26,))
        self.pose_reader.assert_not_called()
        self.assertEqual(self.store.load_training_rows("fusion")[0][2].shape, (54,))
        self.pose_reader.assert_called_once_with(self.root / "高远球001/video.mp4")
        self.assertEqual(self.store.load_training_rows("pose")[0][2].shape, (28,))

    def test_sensor_outage_leaves_blanks_and_marks_interruption(self):
        recording = self.create()
        for pts in [0, 16667, 150000]:
            recording.push(*video_frame(pts))
        meta = recording.finish(CaptureEnd(packets=[packet(6, 9)], frames=3, interrupted=True), self.store)
        rows = self.read_csv(self.root / meta["rawFolder"])
        self.assertTrue(meta["interrupted"])
        self.assertEqual(meta["missingFrames"], 1)
        self.assertEqual([r["sequence"] for r in rows], ["6", "6", ""])
        self.assertEqual(rows[-1]["imu_missing"], "1")
        for field in ("latency_ms", "sync_delta_ms", "ax", "gy_rad_s", "gap"):
            self.assertEqual(rows[-1][field], "")
        self.assertEqual(sum(int(r["packet_count"]) for r in rows), 1)
        self.assertNotIn(None, rows[-1])

    def test_batched_notifications_follow_device_clock_and_drain_late_packet(self):
        recording = self.create()
        for pts in [0, 20000, 40000, 60000]:
            recording.push(*video_frame(pts))
        # Two 60 ms bursts. The second one carries one final sample that
        # belongs to the video and two from after the stop.
        received = [packet(i, 40 if i < 3 else 100) for i in range(6)]
        meta = recording.finish(
            CaptureEnd(packets=received, frames=4, stopped_at_ms=EPOCH + 65), self.store,
        )
        folder = self.root / meta["rawFolder"]
        rows = self.read_csv(folder)
        self.assertEqual([int(r["sequence"]) for r in rows], [0, 1, 2, 3])
        self.assertEqual([float(r["sync_delta_ms"]) for r in rows], [0] * 4)
        self.assertEqual([float(r["receipt_delta_ms"]) for r in rows], [40, 20, 0, 40])
        self.assertTrue(all(r["sync_source"] == "device" for r in rows))
        self.assertEqual(meta["imuSamplesCount"], 4)
        restored = list(read_imu(folder / "frames.csv", meta["frameOriginMs"]))
        self.assertEqual([p["tMs"] for p in restored], [0, 20, 40, 60])
        self.assertEqual([p["time"] - EPOCH for p in restored], [40, 40, 40, 100])

    def test_timestamp_wrap_is_valid_but_reset_uses_receipts(self):
        first, second = packet(0, 20), packet(1, 20)
        first.timestamp, second.timestamp = 2**32 - 5, 15
        self.assertEqual(sampling_times([first, second]), ([EPOCH, EPOCH + 20], "device"))
        first.timestamp = 1024
        self.assertEqual(sampling_times([first, second]), ([EPOCH + 20, EPOCH + 20], "receipt"))

    def test_truncation_no_match_and_invalid_frame_do_not_publish(self):
        for n, delta in [(2, 0), (1, 500)]:
            recording = self.create()
            recording.push(*video_frame(0))
            with self.assertRaises(ValueError):
                recording.finish(CaptureEnd(frames=n, packets=[packet(1, delta)]), self.store)
            recording.close()
        recording = self.create()
        with self.assertRaises(ValueError):
            recording.push(b"bad", EPOCH)
        recording.push(*video_frame(0))
        with self.assertRaises(ValueError):
            recording.push(*video_frame(0))
        recording.close()
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(self.store.summary()["total"], 0)


if __name__ == "__main__":
    unittest.main()
