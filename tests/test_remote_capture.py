import csv
from base64 import b64encode
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from access_policy import AccessPolicy, public_origin
from action_pipeline import DatasetStore
from imu_bridge import ImuBridge, PACKET
from raw_capture import CaptureEnd, CaptureInfo, HEADER, Packet, RawCapture, VP8


class RemoteCaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.store = DatasetStore(self.path / "dataset", capture_dir=self.path / "captures")

    def make_capture(self):
        info = CaptureInfo(label="serve", label_name="发球", fps=30, device="racket", transport="vp8")
        capture = RawCapture(self.store.capture_dir, info)
        self.addCleanup(capture.close)
        return capture

    def save(self, clipped=None, reason=""):
        recording = self.make_capture()
        client_clock = 1_780_000_000_000
        encoder = av.CodecContext.create("libvpx", "w")
        encoder.width, encoder.height = 96, 48
        encoder.time_base = Fraction(1, 1000000)
        encoder.pix_fmt = "yuv420p"
        encoder.options = {"deadline": "realtime", "lag-in-frames": "0"}
        for i, pts in enumerate([0, 33000, 66133, 101000, 134300, 167000, 201000, 234100]):
            image = np.zeros((48, 96, 3), dtype=np.uint8)
            image[:, :40, :] = 230
            frame = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(format="yuv420p")
            frame.pts = pts
            frames = encoder.encode(frame)
            self.assertEqual(len(frames), 1)
            payload = HEADER.pack(5_000_000 + pts, client_clock + pts / 1000, 96, 48, VP8)
            # Deliberately offset the server 8h and vary the upload delay.
            recording.push(payload + bytes(frames[0]), client_clock + 28800000 + i * 130)
        packets = [
            Packet(sequence=i, timestamp=1000+i*10, time=client_clock+i*10, page_ms=client_clock+i*10+4,
                   raw=[32767 if i == clipped else 0, 0, 2048, 164, 0, 0], protocol=2,
                   a=[0, 0, 9.80665], g=[0.17, 0, 0])
            for i in range(25)]
        return recording.finish(CaptureEnd(frames=8, packets=packets, reason=reason), self.store)

    def test_decoded_pts_follow_browser_and_csv_carries_units(self):
        sample = self.save(clipped=12)
        self.assertEqual(sample["trainingStatus"], "ready")
        self.assertEqual(sample["quality"]["clipped"], 1)
        video = self.store.capture_file(sample["id"], "video.mp4")
        with self.store.capture_file(sample["id"], "frames.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        with av.open(str(video)) as movie:
            frames = list(movie.decode(video=0))
            self.assertEqual(len(frames), 8)
            self.assertEqual([round(f.time * 1000, 3) for f in frames], [float(r["video_pts_ms"]) for r in rows])
            self.assertGreater(frames[2].to_ndarray(format="rgb24")[20, 12, 0], 200)
        self.assertTrue(all(not r["frame_transport_ms"] and r["imu_protocol"] == "2" for r in rows))
        self.assertTrue(all(abs(float(r["sync_delta_ms"])) <= 5 for r in rows))
        self.assertEqual(sum(len(json.loads(r["packets_json"])) for r in rows), 25)
        self.assertIsNone(self.store.capture_file(sample["id"], "../index.json"))
        self.assertIsNone(self.store.capture_file("arbitrary", "video.mp4"))

    def test_training_exclusions_persist_without_changing_capture_or_index(self):
        review = self.save(clipped=0)
        self.save(reason="backlog")
        self.save(clipped=13)
        before = self.store.index_path.read_bytes()
        self.assertEqual(self.store.summary()["trainingCounts"], {"ready": 1, "review": 1, "excluded": 1})
        self.assertEqual(len(self.store.load_training_rows("imu")), 1)
        self.store.set_review(review["id"], "include")
        fresh = DatasetStore(self.store.dir, capture_dir=self.store.capture_dir)
        self.assertEqual(len(fresh.load_training_rows("imu")), 2)
        fresh.set_review(review["id"], "auto")
        self.assertEqual(len(fresh.load_training_rows("imu")), 1)
        self.assertEqual(before, self.store.index_path.read_bytes())
        self.assertTrue(fresh.capture_file(review["id"], "video.mp4").exists())
        with self.assertRaises(KeyError):
            fresh.set_review("unknown", "include")

    def test_rejects_broken_or_mismatched_frame(self):
        capture = self.make_capture()
        for kind, data in [(0, bytes(6912)), (VP8, b"bad"), (VP8, b"\x01abc")]:
            with self.assertRaises(ValueError):
                capture.push(HEADER.pack(0, 1000, 96, 48, kind) + data, 1000)
        self.assertFalse(self.store.summary()["samples"])

    def test_v2_packet_units_and_moving_tare(self):
        bridge = ImuBridge()
        state = bridge._devices["01"]
        state.status, bridge._selected = "connected", "01"
        for i in range(10):
            bridge._handle_packet(state, PACKET.pack(2, 0, i, 1000+i*10, 0, 0, 2048, 164, 0, 0))
        self.assertEqual(state.sample["accel_magnitude_g"], 1.0)
        self.assertEqual(state.sample["gyro_magnitude_dps"], 10.0)
        self.assertEqual(state.public()["targetRateHz"], 100)
        bridge.calibrate()
        bridge._handle_packet(state, PACKET.pack(2, 0, 10, 1100, 0, 0, 2048, 164, 0, 0))
        self.assertEqual(state.sample["gyro_magnitude_dps"], 0)
        self.assertEqual(state.history[-1]["raw"][3], 164)
        bridge._handle_packet(state, PACKET.pack(2, 0, 11, 1110, 0, 1000, 2048, 500, 0, 0))
        with self.assertRaisesRegex(RuntimeError, "移动"):
            bridge.calibrate()


class AccessTests(unittest.IsolatedAsyncioTestCase):
    async def try_access(self, *, public=True, host="court.example", scheme="wss",
                         path="/ws/capture", origin="https://court.example", user="studio"):
        sent = []
        async def accepted(scope, receive, send):
            sent.append("accepted")
        async def reply(message):
            sent.append(message.get("status", message["type"]))
        scheme_type = "websocket" if scheme.startswith("ws") else "http"
        auth = ("Basic " + b64encode((user + ":example-password").encode()).decode()) if user else ""
        headers = {"host": host, "origin": origin, "authorization": auth}
        scope = {"type": scheme_type, "path": path, "scheme": scheme,
                 "headers": [(k.encode(), v.encode()) for k, v in headers.items() if v]}
        await AccessPolicy(accepted, "https://court.example" if public else "", "example-password")(scope, None, reply)
        return sent[0]

    async def test_only_authenticated_same_origin_remote_traffic(self):
        self.assertEqual(await self.try_access(), "accepted")
        for args in ({"user": ""}, {"scheme": "ws"}, {"origin": ""}, {"path": "/ws/imu"},
                     {"origin": "https://different.example"}, {"host": "different.example"}, {"public": False}):
            self.assertEqual(await self.try_access(**args), "websocket.close")
        self.assertEqual(await self.try_access(scheme="https", path="/api/imu/scan"), 403)
        self.assertEqual(await self.try_access(scheme="https", path="/api/health", user=""), 401)
        self.assertEqual(await self.try_access(scheme="https", path="/", user="wrong"), 401)
        self.assertEqual(await self.try_access(scheme="https", path="/api/health", origin=""), "accepted")
        self.assertEqual(await self.try_access(scheme="http", path="/", host="127.0.0.1:8000",
                                              public=False, origin=""), "accepted")
        with self.assertRaises(ValueError):
            public_origin("http://court.example")
