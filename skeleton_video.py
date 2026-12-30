"""Convert captured dataset videos into privacy-safe YOLO skeleton-only MP4s.

Reads the original video.mp4, runs YOLO-Pose on every frame, draws only the
anatomical skeleton onto a pure black canvas, encodes a replacement MP4 with
identical presentation timestamps, and persists the extracted keypoints to
pose.json so downstream Pose/Fusion action training continues to work without
re-running YOLO on the stick-figure video.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np

from pose_platform import COCO_LINKS, COCO_NAMES

logger = logging.getLogger("badminton.skeleton_video")

# BGR colors matching the Studio left/right/center palette
COLOR_LEFT = (248, 189, 56)    # #38bdf8 sky blue
COLOR_RIGHT = (153, 211, 52)   # #34d399 emerald
COLOR_CENTER = (208, 243, 167) # #a7f3d0 mint
COLOR_BG = (0, 0, 0)           # pure black background


def _side_color(name: str) -> tuple[int, int, int]:
    lower = name.lower()
    if "left" in lower:
        return COLOR_LEFT
    if "right" in lower:
        return COLOR_RIGHT
    return COLOR_CENTER


def render_skeleton_frame(
    width: int,
    height: int,
    people: list[list[dict[str, Any]]],
    conf_threshold: float = 0.2,
) -> np.ndarray:
    """Render all detected YOLO COCO-17 skeletons on a pure black BGR canvas."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if not people:
        return canvas

    line_w = max(2, round(width / 320))
    dot_r = max(3, round(width / 220))

    for person in people:
        if len(person) < len(COCO_NAMES):
            continue
        for a, b in COCO_LINKS:
            pa, pb = person[a], person[b]
            if pa["confidence"] < conf_threshold or pb["confidence"] < conf_threshold:
                continue
            xa, ya = int(round(pa["x"])), int(round(pa["y"]))
            xb, yb = int(round(pb["x"])), int(round(pb["y"]))
            if (xa <= 0 and ya <= 0) or (xb <= 0 and yb <= 0):
                continue
            color = _side_color(pa["name"] or pb["name"])
            cv2.line(canvas, (xa, ya), (xb, yb), color, line_w, lineType=cv2.LINE_AA)

        for pt in person:
            if pt["confidence"] < conf_threshold:
                continue
            x, y = int(round(pt["x"])), int(round(pt["y"]))
            if x <= 0 and y <= 0:
                continue
            color = _side_color(pt["name"])
            cv2.circle(canvas, (x, y), dot_r + 1, (18, 24, 38), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (x, y), dot_r, color, -1, lineType=cv2.LINE_AA)

    return canvas


def _extract_yolo_people(result) -> list[list[dict[str, Any]]]:
    people: list[list[dict[str, Any]]] = []
    if result.keypoints is None:
        return people
    keypoints = result.keypoints.cpu()
    xy = keypoints.xy.tolist()
    scores = (
        keypoints.conf.tolist()
        if keypoints.conf is not None
        else [[1.0] * len(COCO_NAMES) for _ in xy]
    )
    for coords, confs in zip(xy, scores):
        if len(coords) != len(COCO_NAMES):
            continue
        people.append([
            {
                "name": COCO_NAMES[i],
                "x": float(p[0]),
                "y": float(p[1]),
                "confidence": float(confs[i]),
            }
            for i, p in enumerate(coords)
        ])
    return people


def convert_video_to_skeleton(
    video_path: Path,
    pose_engine,
    *,
    confidence: float = 0.25,
    imgsz: int = 640,
    draw_threshold: float = 0.2,
    on_frame=None,
) -> dict[str, Any]:
    """Replace video_path atomically with a pure-black YOLO skeleton-only MP4.

    Also writes sibling pose.json with extracted keypoints so training still works.
    """
    import av

    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    with pose_engine.lock:
        yolo_model = pose_engine.model
        yolo_device = pose_engine.device
        yolo_half = pose_engine.half
    if yolo_model is None:
        raise RuntimeError("YOLO 姿态模型未就绪，请检查 models/*-pose.pt")

    folder = video_path.parent
    tmp_video = Path(tempfile.mktemp(prefix=".skel-", suffix=".mp4", dir=str(folder)))
    pose_rows: list[dict[str, Any]] = []
    frame_count = 0

    try:
        with av.open(str(video_path)) as inp:
            in_stream = inp.streams.video[0]
            width = in_stream.codec_context.width
            height = in_stream.codec_context.height
            rate = in_stream.average_rate or in_stream.base_rate or 30
            time_base = in_stream.time_base

            with av.open(str(tmp_video), mode="w", format="mp4") as out:
                out_stream = out.add_stream("libx264", rate=rate)
                out_stream.width = width
                out_stream.height = height
                out_stream.pix_fmt = "yuv420p"
                out_stream.time_base = time_base
                out_stream.codec_context.time_base = time_base
                out_stream.codec_context.thread_count = 3
                out_stream.options = {"preset": "veryfast", "crf": "18", "bf": "0"}

                for frame in inp.decode(video=0):
                    bgr = frame.to_ndarray(format="bgr24")
                    with pose_engine.lock:
                        result = yolo_model.predict(
                            bgr,
                            conf=confidence,
                            imgsz=imgsz,
                            device=yolo_device,
                            half=yolo_half,
                            verbose=False,
                        )[0]
                    people = _extract_yolo_people(result)
                    if people:
                        t_ms = round(float(frame.time or 0.0) * 1000.0, 3)
                        pose_rows.append({"tMs": t_ms, "firstPerson": people[0]})

                    skel_bgr = render_skeleton_frame(width, height, people, conf_threshold=draw_threshold)
                    out_frame = av.VideoFrame.from_ndarray(skel_bgr, format="bgr24")
                    out_frame.pts = frame.pts
                    out_frame.time_base = time_base
                    for pkt in out_stream.encode(out_frame):
                        out.mux(pkt)
                    frame_count += 1
                    if on_frame:
                        on_frame(frame_count)

                for pkt in out_stream.encode():
                    out.mux(pkt)

        if frame_count == 0 or not tmp_video.is_file() or tmp_video.stat().st_size == 0:
            raise RuntimeError("骨架视频编码失败（未输出有效帧）")

        # Save extracted pose keypoints atomically before replacing the raw video
        pose_path = folder / "pose.json"
        tmp_pose = folder / ".pose.json.tmp"
        tmp_pose.write_text(json.dumps(pose_rows, ensure_ascii=False), encoding="utf-8")
        tmp_pose.replace(pose_path)

        # Atomically replace original video.mp4 with the skeleton-only MP4
        os.replace(tmp_video, video_path)
        return {
            "frames": frame_count,
            "poseFrames": len(pose_rows),
            "sizeBytes": video_path.stat().st_size,
        }
    except Exception:
        tmp_video.unlink(missing_ok=True)
        raise


class SkeletonVideoManager:
    """Background worker for single or batch skeleton-only video conversion."""

    def __init__(self, dataset_store, pose_engine):
        self.dataset_store = dataset_store
        self.pose_engine = pose_engine
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "status": "idle",
            "mode": "",
            "currentSample": "",
            "done": 0,
            "total": 0,
            "skipped": 0,
            "failed": 0,
            "progress": 0,
            "elapsedSec": 0.0,
            "error": "",
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, sample_id: str | None = None) -> dict[str, Any]:
        if not self.pose_engine.status().get("yoloAvailable"):
            raise RuntimeError("YOLO 姿态模型未就绪，请先在 models 目录放入 *-pose.pt")

        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError("已有骨架视频转换任务正在进行，请等待完成")

        targets = self.dataset_store.skeleton_candidates(sample_id)
        if not targets:
            if sample_id:
                raise ValueError("该样本没有可转换的原视频，或已转为纯骨架视频")
            raise ValueError("资产库中没有需要转换的原视频（均已为纯骨架或不含视频）")

        with self._lock:
            self._state = {
                "status": "running",
                "mode": "single" if sample_id else "batch",
                "currentSample": targets[0].get("rawFolder") or targets[0]["id"],
                "done": 0,
                "total": len(targets),
                "skipped": 0,
                "failed": 0,
                "progress": 1,
                "elapsedSec": 0.0,
                "error": "",
            }

        self._thread = threading.Thread(
            target=self._run,
            args=(targets,),
            name="skeleton-video-worker",
            daemon=True,
        )
        self._thread.start()
        return self.status()

    def _run(self, targets: list[dict[str, Any]]):
        started = time.perf_counter()
        done = 0
        failed = 0
        last_error = ""
        total = len(targets)

        for idx, rec in enumerate(targets):
            name = rec.get("rawFolder") or rec["id"]
            with self._lock:
                self._state.update(
                    currentSample=name,
                    elapsedSec=round(time.perf_counter() - started, 2),
                )
            video_path = self.dataset_store.capture_dir / rec["rawFolder"] / "video.mp4"
            try:
                info = convert_video_to_skeleton(video_path, self.pose_engine)
                self.dataset_store.mark_skeleton_only(rec["id"], info["poseFrames"])
                done += 1
            except Exception as exc:
                logger.exception("Failed to skeletonize sample %s", rec["id"])
                failed += 1
                last_error = str(exc)

            pct = int(round((idx + 1) * 100 / max(total, 1)))
            with self._lock:
                self._state.update(
                    done=done,
                    failed=failed,
                    progress=pct,
                    elapsedSec=round(time.perf_counter() - started, 2),
                )

        with self._lock:
            if done == 0 and failed > 0:
                self._state.update(
                    status="failed",
                    error=last_error or "转换失败",
                    elapsedSec=round(time.perf_counter() - started, 2),
                )
            else:
                self._state.update(
                    status="completed",
                    progress=100,
                    error=last_error if failed else "",
                    elapsedSec=round(time.perf_counter() - started, 2),
                )
