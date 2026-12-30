"""Store unannotated camera frames and time-aligned BLE packets, without ML."""

from bisect import bisect_left
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from struct import Struct
import tempfile
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


# VideoFrame.timestamp (microseconds), time read on host (epoch ms), width, height, format.
HEADER = Struct("<ddHHB")
PIXELS = ("yuv420p", "nv12", "bgra", "rgba", "bgr0", "rgb0")
VP8 = 6
TIME_BASE = Fraction(1, 1_000_000)
MATCH_MS = 50
MAX_SECONDS = 120


class Packet(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    sequence: int = Field(ge=0, le=65535)
    timestamp: int = Field(ge=0, le=4294967295)
    time: float
    page_ms: float
    raw: tuple[int, int, int, int, int, int]
    a: tuple[float, float, float]
    g: tuple[float, float, float]
    gap: bool = False
    protocol: Literal[1, 2] = 1


class CaptureInfo(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)
    label: str = Field(min_length=1, max_length=40)
    label_name: str = Field(min_length=1, max_length=40)
    modality: Literal["fusion", "pose", "imu"] = "fusion"
    device: str = Field(default="", max_length=100)
    fps: float | None = Field(default=None, ge=1, le=120)
    transport: Literal["raw", "vp8"] = "raw"

    @model_validator(mode="after")
    def require_inputs(self):
        if self.modality != "imu" and self.fps is None:
            raise ValueError("视频采集需要帧率")
        if self.modality != "pose" and not self.device:
            raise ValueError("传感器采集需要球拍标识")
        return self


class CaptureEnd(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    packets: list[Packet] = Field(default_factory=list, max_length=16000)
    frames: int = Field(default=0, ge=0, le=15000)
    interrupted: bool = False
    reason: Literal["", "camera", "backlog", "encoder", "bluetooth", "timeout", "flush"] = ""
    stopped_at_ms: float | None = None
    started_at_ms: float | None = None


def folder_stem(name):
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(". ") or "动作"
    return stem + ("-" if stem[-1].isdigit() else "")


def _nearest(times, target):
    i = bisect_left(times, target)
    if i and (i == len(times) or target - times[i - 1] <= times[i] - target):
        return i - 1
    return i


def sampling_times(samples):
    """Place the ESP32 millisecond clock on the same host timeline as video.

    Windows can deliver three consecutive 20 ms samples in a single
    notification burst. Preserve their device intervals, including gaps and
    uint32 wraps. The smallest observed offset still includes the unknown
    minimum link latency. Never extrapolate through an invalid/reset clock.
    """
    arrivals = [p.time for p in samples]
    if len(samples) < 2:
        return arrivals, "receipt"
    elapsed = [0]
    for prev, current in zip(samples, samples[1:]):
        step = (current.timestamp - prev.timestamp) & 0xFFFFFFFF
        if not step or elapsed[-1] + step > (MAX_SECONDS + 10) * 1000:
            return arrivals, "receipt"
        elapsed.append(elapsed[-1] + step)
    start = min(t - dt for t, dt in zip(arrivals, elapsed))
    return [start + dt for dt in elapsed], "device"


COLUMNS = (
    "frame_index", "video_pts_ms", "frame_time_ms", "frame_read_ms", "frame_transport_ms",
    "device", "imu_missing", "sequence", "device_timestamp_ms", "imu_time_ms",
    "sync_delta_ms", "latency_ms", "gap",
    "ax", "ay", "az", "gx", "gy", "gz",
    "ax_m_s2", "ay_m_s2", "az_m_s2", "gx_rad_s", "gy_rad_s", "gz_rad_s",
    "imu_sample_ms", "receipt_delta_ms", "sync_source", "packet_count", "packets_json", "imu_protocol",
)


def _capture_packets(packets, stopped_at_ms, started_at_ms=None):
    unique = {}
    for p in packets:
        # Keep first arrival, including BLE batches with identical timestamps.
        unique.setdefault((p.sequence, p.timestamp), p)
    samples = sorted(unique.values(), key=lambda p: p.time)
    sample_times, source = sampling_times(samples)
    # The client drains one final BLE batch. Only include late arrivals that
    # were actually sampled before the stop, never the next movement.
    start = bisect_left(sample_times, started_at_ms) if started_at_ms is not None else 0
    end = len(sample_times)
    while end and stopped_at_ms is not None and sample_times[end - 1] > stopped_at_ms:
        end -= 1
    if start >= end:
        raise ValueError("采集时段内没有有效传感器数据")
    return samples[start:end], sample_times[start:end], source


IMU_COLUMNS = (
    "sample_index", "device", "sequence", "device_timestamp_ms", "imu_sample_ms",
    "imu_time_ms", "page_ms", "latency_ms", "gap", "imu_protocol", "sync_source",
    "ax", "ay", "az", "gx", "gy", "gz",
    "ax_m_s2", "ay_m_s2", "az_m_s2", "gx_rad_s", "gy_rad_s", "gz_rad_s",
)


def write_imu_csv(path, end, device):
    samples, times, source = _capture_packets(end.packets, end.stopped_at_ms, end.started_at_ms)
    start = times[0] if end.started_at_ms is None else end.started_at_ms
    stop = times[-1] if end.stopped_at_ms is None else end.stopped_at_ms
    if not 0 <= stop - start <= (MAX_SECONDS + 2) * 1000:
        raise ValueError("传感器采集时长无效")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(IMU_COLUMNS)
        for i, (p, sampled) in enumerate(zip(samples, times)):
            writer.writerow([
                i, device, p.sequence, p.timestamp, sampled, p.time, p.page_ms,
                round(p.page_ms - p.time, 3), int(p.gap), p.protocol, source,
                *p.raw, *p.a, *p.g,
            ])
    return len(samples), start, (stop - start) / 1000


def imu_row(row):
    """Restore an IMU-only row without inventing a camera clock or frame."""
    return {
        "sequence": int(row["sequence"]), "timestamp": int(row["device_timestamp_ms"]),
        "imu_sample_ms": float(row["imu_sample_ms"]), "time": float(row["imu_time_ms"]),
        "page_ms": float(row["page_ms"]), "protocol": int(row["imu_protocol"]),
        "gap": bool(int(row["gap"])),
        "raw": [int(row[k]) for k in ("ax", "ay", "az", "gx", "gy", "gz")],
        "a": [float(row[k]) for k in ("ax_m_s2", "ay_m_s2", "az_m_s2")],
        "g": [float(row[k]) for k in ("gx_rad_s", "gy_rad_s", "gz_rad_s")],
    }


def write_aligned_csv(path, frames, packets, device, stopped_at_ms=None):
    # Camera timestamps have their own origin. Anchor the relative PTS to the
    # least delayed read, preserving actual variable frame intervals.
    origin = min(read - pts / 1000 for pts, read, _ in frames)
    times = [origin + pts / 1000 for pts, _, _ in frames]
    samples, sample_times, source = _capture_packets(packets, stopped_at_ms)
    groups = [[] for _ in times]
    for p, sampled in zip(samples, sample_times):
        groups[_nearest(times, sampled)].append({**p.model_dump(), "imu_sample_ms": sampled})
    missing = 0
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for i, (pts, read, received) in enumerate(frames):
            j = _nearest(sample_times, times[i])
            packet = samples[j]
            delta = sample_times[j] - times[i]
            absent = abs(delta) > MATCH_MS
            missing += int(absent)
            fields = [""] * 20 if absent else [
                packet.sequence, packet.timestamp, round(packet.time, 3),
                round(delta, 3), round(packet.page_ms - packet.time, 3), int(packet.gap),
                *packet.raw, *packet.a, *packet.g, round(sample_times[j], 3), round(packet.time - times[i], 3),
            ]
            writer.writerow([
                i, pts / 1000, round(times[i], 3), round(read, 3),
                "" if received is None else round(received - read, 3),
                device, int(absent), *fields, source, len(groups[i]),
                json.dumps(groups[i], separators=(",", ":"), allow_nan=False), packet.protocol,
            ])
    return len(samples), missing, origin


class RawCapture:
    """Stage only the requested streams, then publish a verified sample."""

    def __init__(self, root: Path, info: CaptureInfo):
        if info.modality != "imu":
            import av

            av.Codec("libx264", "w")
        self.info = info
        self.frames = []
        self.output = None
        self.decoder = None
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root, prefix=".pending-")
        self.path = Path(self.temp.name) / "sample"
        self.path.mkdir()
        self.video = self.path / "video.mp4"

    def close(self):
        try:
            if self.output is not None:
                self.output.close()
                self.output = None
        finally:
            self.temp.cleanup()

    def _open(self, av, width, height):
        self.output = av.open(str(self.video), mode="w", format="mp4")
        self.stream = self.output.add_stream("libx264", rate=Fraction(self.info.fps).limit_denominator(1001))
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = TIME_BASE
        self.stream.codec_context.time_base = TIME_BASE
        self.stream.codec_context.thread_count = 3
        self.stream.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "16", "bf": "0"}

    def push(self, payload, received_ms):
        if self.info.modality == "imu":
            raise ValueError("仅球拍模式不接收视频帧")
        import av

        if len(payload) < HEADER.size:
            raise ValueError("视频帧不完整")
        stamp, read, w, h, kind = HEADER.unpack_from(payload)
        if not (math.isfinite(stamp) and math.isfinite(read)) or kind > VP8:
            raise ValueError("视频时间或格式无效")
        if (kind == VP8) != (self.info.transport == "vp8"):
            raise ValueError("摄像头传输格式与会话不符")
        if min(w, h) < 2 or w % 2 or h % 2 or w * h > 3840 * 2160:
            raise ValueError("采集分辨率不受支持，请选择 720p 或 1080p")
        size = w * h * 3 // 2 if kind < 2 else w * h * 4
        if kind != VP8 and len(payload) != HEADER.size + size:
            raise ValueError("视频帧字节数不匹配")
        if not self.frames:
            self.first_timestamp = stamp
            self._open(av, w, h)
        elif (w, h) != (self.stream.width, self.stream.height):
            raise ValueError("采集中分辨率发生变化")
        pts = round(stamp - self.first_timestamp)
        if self.frames and pts <= self.frames[-1][0]:
            raise ValueError("摄像头帧时间不递增")
        if pts > (MAX_SECONDS + 2) * 1_000_000 or len(self.frames) >= 15000:
            raise ValueError("超过单条样本时长上限")
        if kind == VP8:
            # Camera and BLE share the browser's clock. Server time is unrelated.
            frame = self._decode_vp8(av, payload[HEADER.size:], w, h)
            received_ms = None
        else:
            pixels = np.frombuffer(payload, dtype=np.uint8, offset=HEADER.size)
            shape = (h * 3 // 2, w) if kind < 2 else (h, w, 4)
            fmt = PIXELS[kind] if kind < 2 else ("bgra" if kind in (2, 4) else "rgba")
            frame = av.VideoFrame.from_ndarray(pixels.reshape(shape), format=fmt)
        frame.pts = pts
        frame.time_base = TIME_BASE
        for packet in self.stream.encode(frame):
            self.output.mux(packet)
        self.frames.append((pts, read, received_ms))

    def _decode_vp8(self, av, data, width, height):
        if not 3 <= len(data) <= 8 * 1024 * 1024:
            raise ValueError("压缩视频帧长度无效")
        if not data[0] & 1:
            if (len(data) < 10 or data[3:6] != b"\x9d\x01\x2a"
                    or (int.from_bytes(data[6:8], "little") & 0x3fff) != width
                    or (int.from_bytes(data[8:10], "little") & 0x3fff) != height):
                raise ValueError("压缩视频关键帧尺寸无效")
        elif self.decoder is None:
            raise ValueError("压缩视频缺少首个关键帧")
        if self.decoder is None:
            self.decoder = av.CodecContext.create("vp8", "r")
            self.decoder.thread_count = 1
        frames = self.decoder.decode(av.Packet(data))
        if (len(frames) != 1 or frames[0].is_corrupt
                or (frames[0].width, frames[0].height) != (width, height)):
            raise ValueError("压缩传输中出现不可用视频帧")
        return frames[0]

    def _finish_video(self):
        import av

        for packet in self.stream.encode():
            self.output.mux(packet)
        self.output.close()
        self.output = None
        # Verify the actual stored presentation timestamps without decoding or running a model.
        with av.open(str(self.video)) as movie:
            stored = [round(p.pts * p.time_base * 1_000_000) for p in movie.demux(video=0) if p.pts is not None]
            duration = movie.duration / 1_000_000
        if stored != [row[0] for row in self.frames]:
            raise ValueError("MP4 实际视频帧与采集时间轴不一致")
        return duration

    def finish(self, end: CaptureEnd, store):
        mode = self.info.modality
        if len(self.frames) != end.frames or bool(end.frames) != (mode != "imu"):
            raise ValueError("视频帧缺失或与采集模式不符，未保存")
        if bool(end.packets) != (mode != "pose"):
            raise ValueError("传感器数据缺失或与采集模式不符，未保存")
        count = missing = 0
        if mode == "imu":
            count, origin, duration = write_imu_csv(self.path / "imu.csv", end, self.info.device)
        else:
            duration = self._finish_video()
            if mode == "fusion":
                count, missing, origin = write_aligned_csv(
                    self.path / "frames.csv", self.frames, end.packets, self.info.device, end.stopped_at_ms,
                )
                if missing == end.frames:
                    raise ValueError("所有视频帧均缺少同步 IMU 数据，请检查传感器连接")
            else:
                origin = min(read - pts / 1000 for pts, read, _ in self.frames)
        meta = {
            "label": self.info.label, "labelName": self.info.label_name,
            "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(origin / 1000)),
            "durationSec": round(duration, 3), "modality": mode,
            "videoFramesCount": end.frames, "imuSamplesCount": count, "poseFramesCount": 0,
            "missingFrames": missing, "interrupted": end.interrupted or bool(end.reason),
            "stopReason": end.reason,
        }
        if mode != "imu":
            meta.update(transport=self.info.transport, resolution=f"{self.stream.width}×{self.stream.height}",
                        frameOriginMs=origin)
        else:
            meta["imuOriginMs"] = origin
        if mode != "pose":
            meta["device"] = self.info.device
        return store.publish_capture(self.path, folder_stem(self.info.label_name), meta)


def read_imu(path: Path, origin: float):
    """Restore every packet exactly once, including those between video frames."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = [imu_row(row)] if "sample_index" in row else json.loads(row["packets_json"])
            for packet in group:
                yield {**packet, "tMs": round(packet.get("imu_sample_ms", packet["time"]) - origin, 3)}
