"""Offline badminton match action detection powered by Badminton Match Analyzer.

Combines YOLO-Pose (players), YOLO-Ball (shuttlecock), and the temporal
Badminton Match Analyzer event model (events.pt) to detect every racket
contact, hitter court end (far/near), stroke family, and forehand/backhand side
across an offline video clip.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

from shuttle_detection import filter_candidates

logger = logging.getLogger("badminton.match_analyzer")

FAMILY_NAMES: dict[str, str] = {
    "serve": "发球",
    "clear": "高远球",
    "drive": "平抽球",
    "smash": "杀球",
    "net": "网前球",
    "drop": "吊球",
    "lift": "挑球",
    "other": "其他",
    "block": "挡球",
    "push": "推球",
    "net kill": "扑球",
}

SIDE_NAMES: dict[str, str] = {
    "forehand": "正手",
    "backhand": "反手",
}

COURT_END_NAMES: dict[str, str] = {
    "far": "远端",
    "near": "近端",
}

SERVE_TYPE_NAMES: dict[str, str] = {
    "short": "发小球",
    "long": "发高远球",
}

MAX_FRAMES = 4500  # ~2.5 min at 30 fps to prevent unbounded offline runs


def find_event_weights(root: Path, model_dir: Path, override: str | None = None) -> Path:
    if override:
        return Path(override)
    for candidate in (
        model_dir / "events.pt",
        root / "github" / "badminton-match-analyzer" / "demo_run" / "events.pt",
        root / "github" / "badminton-match-analyzer" / "weights" / "events.pt",
    ):
        if candidate.is_file():
            return candidate
    return model_dir / "events.pt"


def _ensure_analyzer_importable(root: Path) -> Path:
    backend_dir = root / "github" / "badminton-match-analyzer" / "backend"
    if not (backend_dir / "badminton" / "event_model.py").is_file():
        raise RuntimeError("未找到 Badminton Match Analyzer 源码目录 (github/badminton-match-analyzer/backend)")
    backend_str = str(backend_dir)
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)
    return backend_dir


def format_events(raw_events: list[dict[str, Any]], fps: float) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for idx, ev in enumerate(raw_events, start=1):
        family = str(ev.get("family", "other"))
        side = str(ev.get("side", "forehand"))
        court_end = str(ev.get("court_end", "near"))
        serve_type = ev.get("serve_type")
        scores_map = ev.get("family_scores") or {}
        top_families = [
            {
                "label": k,
                "name": FAMILY_NAMES.get(k, k),
                "score": round(float(v), 4),
            }
            for k, v in sorted(scores_map.items(), key=lambda item: -float(item[1]))[:4]
        ]
        time_s = float(ev.get("time_s", ev.get("frame", 0) / max(fps, 1.0)))
        formatted.append({
            "index": idx,
            "frame": int(ev["frame"]),
            "timeSec": round(time_s, 3),
            "score": round(float(ev.get("score", 0.0)), 4),
            "courtEnd": court_end,
            "courtEndName": COURT_END_NAMES.get(court_end, court_end),
            "courtEndScore": round(float(ev.get("court_end_score", 0.0)), 4),
            "kind": str(ev.get("kind", "shot")),
            "family": family,
            "familyName": FAMILY_NAMES.get(family, family),
            "familyScore": round(float(ev.get("family_score", 0.0)), 4),
            "side": side,
            "sideName": SIDE_NAMES.get(side, side),
            "sideScore": round(float(ev.get("side_score", 0.0)), 4),
            "serveType": serve_type,
            "serveTypeName": SERVE_TYPE_NAMES.get(serve_type, serve_type) if serve_type else None,
            "topFamilies": top_families,
        })
    return formatted


def summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, dict[str, Any]] = {}
    by_end = {"far": 0, "near": 0}
    for ev in events:
        fam = ev["family"]
        if fam not in by_family:
            by_family[fam] = {"label": fam, "name": ev["familyName"], "count": 0}
        by_family[fam]["count"] += 1
        if ev["courtEnd"] in by_end:
            by_end[ev["courtEnd"]] += 1
    return {
        "totalHits": len(events),
        "byCourtEnd": by_end,
        "byFamily": sorted(by_family.values(), key=lambda x: (-x["count"], x["label"])),
    }


def _detect_far_player(pose_model, frames: list, device, half: bool, width: int, height: int) -> list[list[dict[str, Any]]]:
    """Run a targeted upper-court crop pass for frames missing a far-court player."""
    y1, y2 = int(height * 0.10), int(height * 0.60)
    x1, x2 = int(width * 0.22), int(width * 0.78)
    crops = [img[y1:y2, x1:x2] for img in frames]
    results = pose_model.predict(
        crops,
        device=device,
        imgsz=640,
        conf=0.12,
        half=half,
        verbose=False,
    )
    out: list[list[dict[str, Any]]] = []
    for r in results:
        people: list[dict[str, Any]] = []
        if r.boxes is not None and r.keypoints is not None:
            boxes = r.boxes.data.cpu().tolist()
            kpts = r.keypoints.data.cpu().tolist()
            for box, kp in zip(boxes, kpts):
                bx1, by1, bx2, by2, conf = box[:5]
                if by2 - by1 < height * 0.08:
                    continue
                people.append({
                    "box": [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1],
                    "confidence": float(conf),
                    "keypoints": [[float(px) + x1, float(py) + y1, float(ps)] for px, py, ps in kp],
                })
        out.append(people)
    return out


class MatchAnalyzer:
    """Manages asynchronous offline video action detection using Badminton Match Analyzer."""

    def __init__(self, root: Path, model_dir: Path, pose_engine, shuttle_detector, weights_override: str | None = None):
        self.root = Path(root)
        self.model_dir = Path(model_dir)
        self.pose_engine = pose_engine
        self.shuttle_detector = shuttle_detector
        self.weights = find_event_weights(self.root, self.model_dir, weights_override)
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "status": "idle",
            "stage": "",
            "videoName": "",
            "progress": 0,
            "processedFrames": 0,
            "totalFrames": 0,
            "elapsedSec": 0.0,
            "error": "",
            "result": None,
        }

    def status(self) -> dict[str, Any]:
        backend_ok = (self.root / "github" / "badminton-match-analyzer" / "backend" / "badminton" / "event_model.py").is_file()
        weights_ok = self.weights.is_file()
        pose_ok = bool(self.pose_engine.status().get("yoloAvailable"))
        ball_ok = bool(self.shuttle_detector.status().get("available"))
        error = None
        if not backend_ok:
            error = "未找到 Badminton Match Analyzer 源码目录"
        elif not weights_ok:
            error = f"未找到动作事件权重 ({self.weights.name})"
        elif not pose_ok:
            error = "需要 YOLO 姿态权重 (models/*-pose.pt)"
        elif not ball_ok:
            error = "需要羽毛球鹰眼权重 (yolo11s-ball.pt)"
        return {
            "available": error is None,
            "model": "Badminton Match Analyzer",
            "weights": self.weights.name,
            "error": error,
        }

    def job_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, video_path: Path, video_name: str, *, cleanup_path: Path | None = None) -> dict[str, Any]:
        info = self.status()
        if not info["available"]:
            if cleanup_path and cleanup_path.exists():
                cleanup_path.unlink(missing_ok=True)
            raise RuntimeError(info["error"] or "Badminton Match Analyzer 不可用")
        with self._lock:
            if self._state["status"] == "running":
                if cleanup_path and cleanup_path.exists():
                    cleanup_path.unlink(missing_ok=True)
                raise RuntimeError("已有离线视频动作分析任务正在运行，请等待完成")
            self._state = {
                "status": "running",
                "stage": "准备视频与模型…",
                "videoName": video_name,
                "progress": 2,
                "processedFrames": 0,
                "totalFrames": 0,
                "elapsedSec": 0.0,
                "error": "",
                "result": None,
            }
        self._thread = threading.Thread(
            target=self._run,
            args=(Path(video_path), video_name, cleanup_path),
            name="match-analyzer",
            daemon=True,
        )
        self._thread.start()
        return self.job_status()

    def _update(self, **kwargs):
        with self._lock:
            self._state.update(kwargs)

    def _run(self, video_path: Path, video_name: str, cleanup_path: Path | None):
        started = time.perf_counter()
        try:
            import cv2
            import torch

            _ensure_analyzer_importable(self.root)
            os.environ["BADMINTON_WEIGHTS_DIR"] = str(self.weights.parent)
            import badminton.config as bm_config
            import badminton.event_model as bm_events

            bm_config.WEIGHTS = self.weights.parent
            bm_events.WEIGHTS = self.weights.parent

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise ValueError("无法打开视频文件，请确认格式为 MP4 / WebM / MOV")

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 1.0 or fps > 240.0:
                fps = 30.0
            total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if width <= 0 or height <= 0:
                cap.release()
                raise ValueError("无法读取视频尺寸")

            # Ensure YOLO-Pose and YOLO-Ball are loaded (reusing server engines)
            self._update(stage="加载姿态与羽毛球检测模型…", totalFrames=min(total_est, MAX_FRAMES))
            with self.shuttle_detector.lock:
                self.shuttle_detector._load()
                ball_model = self.shuttle_detector.model
                ball_device = self.shuttle_detector.device
            with self.pose_engine.lock:
                pose_model = self.pose_engine.model
                pose_device = self.pose_engine.device
                pose_half = self.pose_engine.half
            if pose_model is None or ball_model is None:
                cap.release()
                raise RuntimeError("姿态或羽毛球模型未就绪")

            player_rows: list[dict[str, Any]] = []
            shuttle_rows: list[dict[str, Any]] = []
            batch_size = 8 if torch.cuda.is_available() else 4
            frame_idx = 0

            try:
                while frame_idx < MAX_FRAMES:
                    batch: list = []
                    for _ in range(batch_size):
                        if frame_idx + len(batch) >= MAX_FRAMES:
                            break
                        ok, img = cap.read()
                        if not ok:
                            break
                        batch.append(img)
                    if not batch:
                        break

                    with self.pose_engine.lock:
                        pose_res = pose_model.predict(
                            batch,
                            device=pose_device,
                            imgsz=640,
                            conf=0.25,
                            half=pose_half,
                            verbose=False,
                        )
                    with self.shuttle_detector.lock:
                        ball_res = ball_model.predict(
                            batch,
                            device=ball_device,
                            imgsz=960,
                            conf=0.18,
                            max_det=16,
                            half=ball_device != "cpu",
                            verbose=False,
                        )

                    # Identify frames missing a far-court player (y_bottom < 0.55 * H)
                    need_far_indices: list[int] = []
                    batch_people: list[list[dict[str, Any]]] = []
                    for bi, r in enumerate(pose_res):
                        people: list[dict[str, Any]] = []
                        if r.boxes is not None and r.keypoints is not None:
                            boxes = r.boxes.data.cpu().tolist()
                            kpts = r.keypoints.data.cpu().tolist()
                            for box, kp in zip(boxes, kpts):
                                people.append({
                                    "box": [float(v) for v in box[:4]],
                                    "confidence": float(box[4]),
                                    "keypoints": [[float(px), float(py), float(ps)] for px, py, ps in kp],
                                })
                        has_far = any(p["box"][3] < height * 0.55 for p in people)
                        if not has_far:
                            need_far_indices.append(bi)
                        batch_people.append(people)

                    if need_far_indices:
                        with self.pose_engine.lock:
                            far_found = _detect_far_player(
                                pose_model,
                                [batch[bi] for bi in need_far_indices],
                                pose_device,
                                pose_half,
                                width,
                                height,
                            )
                        for bi, extras in zip(need_far_indices, far_found):
                            if extras:
                                best_far = max(extras, key=lambda p: p["confidence"])
                                near_people = [p for p in batch_people[bi] if p["box"][3] >= height * 0.50]
                                batch_people[bi] = [best_far] + near_people[:1]

                    for bi, (people, b_res) in enumerate(zip(batch_people, ball_res)):
                        idx = frame_idx + bi
                        player_rows.append({
                            "frame": idx,
                            "time_s": idx / fps,
                            "players": people[:2],
                        })
                        boxes = b_res.boxes.data.cpu().tolist() if b_res.boxes is not None else []
                        cands = filter_candidates(boxes, width, height, 0.18)
                        if cands:
                            shuttle = {"visible": True, "x": cands[0]["x"], "y": cands[0]["y"]}
                        else:
                            shuttle = {"visible": False}
                        shuttle_rows.append({"frame": idx, "shuttle": shuttle})

                    frame_idx += len(batch)
                    denom = max(total_est, frame_idx, 1)
                    pct = min(85, max(5, int(round(frame_idx * 85 / denom))))
                    self._update(
                        stage=f"提取姿态与球路 ({frame_idx} / {max(total_est, frame_idx)} 帧)…",
                        progress=pct,
                        processedFrames=frame_idx,
                        totalFrames=max(total_est, frame_idx),
                        elapsedSec=round(time.perf_counter() - started, 2),
                    )
            finally:
                cap.release()

            if frame_idx < 8:
                raise ValueError("视频有效帧数过少（至少需要 8 帧）")

            self._update(
                stage="运行 Badminton Match Analyzer 时序动作模型…",
                progress=90,
                processedFrames=frame_idx,
                totalFrames=frame_idx,
                elapsedSec=round(time.perf_counter() - started, 2),
            )
            raw_events = bm_events.predict_events(
                {"mode": "singles", "width": width, "height": height, "fps": fps},
                {"frames": player_rows},
                {"frames": shuttle_rows},
            )
            events = format_events(raw_events, fps)
            elapsed = round(time.perf_counter() - started, 2)
            result = {
                "model": "Badminton Match Analyzer",
                "videoName": video_name,
                "width": width,
                "height": height,
                "fps": round(fps, 2),
                "frames": frame_idx,
                "durationSec": round(frame_idx / fps, 2),
                "elapsedSec": elapsed,
                "events": events,
                "summary": summarize_events(events),
            }
            self._update(
                status="completed",
                stage="分析完成",
                progress=100,
                elapsedSec=elapsed,
                result=result,
            )
        except Exception as exc:
            logger.exception("Match analyzer failed")
            self._update(
                status="failed",
                stage="分析失败",
                error=str(exc),
                elapsedSec=round(time.perf_counter() - started, 2),
            )
        finally:
            if cleanup_path and cleanup_path.exists():
                cleanup_path.unlink(missing_ok=True)


def save_temp_video(raw_bytes: bytes, suffix: str = ".mp4") -> Path:
    if not raw_bytes:
        raise ValueError("上传的视频文件为空")
    safe_suffix = suffix if suffix.lower() in (".mp4", ".webm", ".mov", ".mkv", ".avi") else ".mp4"
    fd, tmp_name = tempfile.mkstemp(prefix="offline-match-", suffix=safe_suffix)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw_bytes)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return Path(tmp_name)
