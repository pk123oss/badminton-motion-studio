"""Training triage from saved packets, independent of camera/ML processing."""
import csv
import json
from pathlib import Path
from raw_capture import imu_row


FILES = {"fusion": ("video.mp4", "frames.csv"), "pose": ("video.mp4",), "imu": ("imu.csv",)}


def supports(meta, target):
    source = meta.get("modality", "fusion")
    return target in FILES and source in (target, "fusion")


def inspect_capture(folder: Path, meta: dict) -> dict:
    """Count each retained IMU packet once, including packets between frames."""
    mode = meta.get("modality", "fusion")
    quality = {}
    if mode != "imu":
        try:
            if not meta["videoFramesCount"] or not (folder / "video.mp4").stat().st_size:
                quality["videoInvalid"] = True
        except (OSError, KeyError):
            quality["videoInvalid"] = True
    if mode != "pose":
        try:
            quality.update(_inspect_packets(folder, meta, mode == "imu"))
        except (OSError, ValueError, KeyError, TypeError, csv.Error, AttributeError):
            quality["imuInvalid"] = True
    if quality.get("videoInvalid") or quality.get("imuInvalid"):
        quality["invalid"] = True
    return quality


def _inspect_packets(folder, meta, standalone):
    total = clipped = gyro_clipped = gaps = missing = frames = 0
    max_delta = 0.0
    previous = None
    at_start = at_end = False
    protocols = set()
    expected = meta["imuSamplesCount" if standalone else "videoFramesCount"]
    with (folder / ("imu.csv" if standalone else "frames.csv")).open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            frames += 1
            if standalone:
                if int(row["sample_index"]) != i:
                    raise ValueError("传感器行号异常")
                group = [imu_row(row)]
            else:
                group = json.loads(row["packets_json"])
                if int(row["frame_index"]) != i or len(group) != int(row["packet_count"]):
                    raise ValueError("帧号或包数异常")
                if int(row["imu_missing"]):
                    missing += 1
                else:
                    max_delta = max(max_delta, abs(float(row["sync_delta_ms"])))
            for packet in group:
                total += 1
                protocols.add(packet.get("protocol", 1))
                seq = packet["sequence"]
                if previous is not None and (seq - previous) % 65536 != 1:
                    gaps += 1
                previous = seq
                raw = packet["raw"]
                if len(raw) != 6:
                    raise ValueError("原始六轴数据异常")
                if any(x in (-32768, 32767) for x in raw[:3]):
                    clipped += 1
                    at_start |= i < 3
                    at_end |= i >= expected - 3
                if any(x in (-32768, 32767) for x in raw[3:]):
                    gyro_clipped += 1
    if frames != expected or total != meta["imuSamplesCount"] or not total or len(protocols) != 1:
        raise ValueError("传感器包数或协议异常")
    return {
        "clipped": clipped, "gyroClipped": gyro_clipped, "protocol": protocols.pop(),
        "edgeStart": at_start, "edgeEnd": at_end, "gaps": gaps,
        "missing": missing, "maxDeltaMs": round(max_delta, 2),
    }


def selection(meta, quality, review, target=None):
    mode = target or meta.get("modality", "fusion")
    override = review.get("targets", {}).get(target)
    decision = override or review.get("decision", "auto")
    invalid = quality.get({"pose": "videoInvalid", "imu": "imuInvalid", "fusion": "invalid"}[mode], False)
    status, reason = "ready", ""
    if invalid:
        status, reason = "excluded", "所需文件缺失或数据不完整"
    elif decision == "exclude":
        status, reason = "excluded", "手动排除" if override else review.get("note") or "手动排除"
    elif decision == "include":
        reason = "人工确认纳入"
    elif meta.get("interrupted"):
        status, reason = "excluded", "采集提前中断"
    elif mode == "fusion" and (meta.get("missingFrames") or quality.get("missing")):
        status, reason = "review", "部分视频帧缺少匹配数据"
    elif mode != "pose" and quality.get("gaps"):
        status, reason = "review", "缺少匹配数据或包序号不连续"
    elif mode != "pose" and (quality.get("edgeStart") or quality.get("edgeEnd")):
        edge = "首尾" if quality["edgeStart"] and quality["edgeEnd"] else ("开头" if quality["edgeStart"] else "末尾")
        unit = "包" if meta.get("modality") == "imu" else "帧"
        status, reason = "review", f"{edge} 3 {unit}内加速度触及量程，请检查动作是否完整"
    return {"trainingStatus": status, "trainingReason": reason, "invalid": invalid,
            "decision": (override or "auto") if target else decision}


def annotate(meta, quality, review):
    return {**meta, "quality": quality, **selection(meta, quality, review),
            "byModality": {m: selection(meta, quality, review, m) for m in FILES if supports(meta, m)}}
