import json
from pathlib import Path
import shutil
import tempfile
import unittest

import av
import numpy as np

from action_pipeline import DatasetStore
from pose_platform import COCO_NAMES, PoseEngine
from skeleton_video import convert_video_to_skeleton, render_skeleton_frame


class SkeletonVideoTests(unittest.TestCase):
    def test_render_skeleton_frame_pure_black_background(self):
        person = [
            {"name": name, "x": 160 + i * 5, "y": 120 + i * 4, "confidence": 0.9}
            for i, name in enumerate(COCO_NAMES)
        ]
        img = render_skeleton_frame(320, 240, [person])
        self.assertEqual(img.shape, (240, 320, 3))
        # Corners must be pure black
        self.assertTrue(np.all(img[0, 0] == 0))
        self.assertTrue(np.all(img[239, 319] == 0))
        # Skeleton pixels must be drawn (non-zero)
        self.assertGreater(int(np.count_nonzero(img)), 200)

    def test_convert_video_replaces_mp4_and_caches_pose_json(self):
        root = Path(__file__).resolve().parents[1]
        engine = PoseEngine(root / "models")
        if not engine.status().get("yoloAvailable"):
            self.skipTest("YOLO pose model not installed")

        # Pick any existing captured video or create a tiny synthetic video
        sample_videos = sorted((root / "data" / "采集").glob("*/video.mp4"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            capture_dir = tmp_dir / "采集"
            sample_dir = capture_dir / "测试样本001"
            sample_dir.mkdir(parents=True)
            target_video = sample_dir / "video.mp4"

            if sample_videos:
                # Copy first 12 frames of a real captured video so test runs fast
                with av.open(str(sample_videos[0])) as src:
                    in_stream = src.streams.video[0]
                    with av.open(str(target_video), "w", format="mp4") as dst:
                        out_s = dst.add_stream("libx264", rate=in_stream.average_rate or 30)
                        out_s.width = in_stream.codec_context.width
                        out_s.height = in_stream.codec_context.height
                        out_s.pix_fmt = "yuv420p"
                        for idx, frame in enumerate(src.decode(video=0)):
                            if idx >= 10:
                                break
                            for pkt in out_s.encode(frame):
                                dst.mux(pkt)
                        for pkt in out_s.encode():
                            dst.mux(pkt)
            else:
                with av.open(str(target_video), "w", format="mp4") as dst:
                    out_s = dst.add_stream("libx264", rate=30)
                    out_s.width, out_s.height, out_s.pix_fmt = 320, 240, "yuv420p"
                    for i in range(6):
                        arr = np.full((240, 320, 3), 180, dtype=np.uint8)
                        frame = av.VideoFrame.from_ndarray(arr, format="bgr24")
                        for pkt in out_s.encode(frame):
                            dst.mux(pkt)
                    for pkt in out_s.encode():
                        dst.mux(pkt)

            info = convert_video_to_skeleton(target_video, engine)
            self.assertGreater(info["frames"], 0)
            self.assertTrue((sample_dir / "pose.json").is_file())

            # Verify replaced video has pure-black background corners (allowing slight H.264 quantization)
            with av.open(str(target_video)) as check:
                decoded = [f.to_ndarray(format="bgr24") for f in check.decode(video=0)]
            self.assertEqual(len(decoded), info["frames"])
            self.assertLess(int(decoded[0][0, 0].max()), 10)
            self.assertLess(int(decoded[0][-1, -1].max()), 10)

            # Verify DatasetStore reads pose.json without calling pose_reader
            called = {"pose_reader": False}
            def fail_reader(_path):
                called["pose_reader"] = True
                raise AssertionError("Should use cached pose.json instead of pose_reader")

            ds_dir = tmp_dir / "dataset"
            ds_dir.mkdir()
            (ds_dir / "index.json").write_text(json.dumps([{
                "id": "raw-test1",
                "label": "clear",
                "labelName": "高远球",
                "modality": "pose",
                "videoFramesCount": info["frames"],
                "imuSamplesCount": 0,
                "poseFramesCount": 0,
                "rawFolder": "测试样本001",
                "serial": 1,
            }]), encoding="utf-8")

            store = DatasetStore(ds_dir, capture_dir=capture_dir, pose_reader=fail_reader)
            # Because pose.json exists, it should already be excluded from skeleton_candidates
            self.assertEqual(store.skeleton_candidates(), [])
            if info["poseFrames"] > 0:
                payload = store._raw_payload(store._records[0], include_pose=True, include_imu=False)
                self.assertEqual(len(payload["pose"]), info["poseFrames"])
                self.assertFalse(called["pose_reader"])


if __name__ == "__main__":
    unittest.main()
