"""Local, single-frame shuttlecock detection. Tracking belongs to each video source."""

import logging
import math
from pathlib import Path
from threading import Lock
from time import perf_counter


logger = logging.getLogger(__name__)
DEFAULT_CONFIDENCE = 0.18
MODEL_NAME = "yolo11s-ball.pt"


def find_weights(model_dir: Path, bundled_dir: Path, override: str | None) -> Path:
    if override:
        return Path(override)
    local = model_dir / MODEL_NAME
    return local if local.is_file() else bundled_dir / "weights" / MODEL_NAME


def filter_candidates(boxes, width: int, height: int, threshold: float) -> list[dict]:
    """Keep small, plausible boxes in image pixels, best confidence first."""
    candidates = []
    for x1, y1, x2, y2, score, _class in boxes:
        if not all(map(math.isfinite, (x1, y1, x2, y2, score))) or not threshold <= score <= 1:
            continue
        w, h = x2 - x1, y2 - y1
        if min(w, h) <= 0 or max(w, h) > 4 * min(w, h) or w * h > 0.004 * width * height:
            continue
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        if 0 <= x < width and 0 <= y < height:
            candidates.append({
                "x": round(x, 2), "y": round(y, 2),
                "w": round(w, 2), "h": round(h, 2), "confidence": round(score, 4),
            })
    return sorted(candidates, key=lambda item: item["confidence"], reverse=True)[:8]


class ShuttleDetector:
    def __init__(self, weights: Path):
        self.weights = weights
        self.lock = Lock()
        self.model = None
        self.error = None
        self.device = "cpu"

    def status(self):
        error = self.error
        if not self.weights.is_file():
            error = f"未找到羽毛球权重，请将 {self.weights.name} 放入模型目录"
        return {
            "available": error is None,
            "loaded": self.model is not None,
            "model": self.weights.name,
            "error": error,
            "defaultConfidence": DEFAULT_CONFIDENCE,
        }

    def _load(self):
        # Avoid allocating GPU memory or invoking Ultralytics' download logic on startup.
        if self.model is not None:
            return
        if error := self.status()["error"]:
            raise RuntimeError(error)
        try:
            import torch
            from ultralytics import YOLO

            model = YOLO(str(self.weights))
            if model.task != "detect" or len(model.names) != 1:
                raise ValueError("需要单类别羽毛球检测权重")
            self.device = 0 if torch.cuda.is_available() else "cpu"
            self.model = model
        except Exception as exc:
            logger.exception("Could not load shuttlecock weights")
            self.error = "羽毛球模型加载失败，请检查权重与依赖后重启平台"
            raise RuntimeError(self.error) from exc

    def detect(self, frame, confidence=DEFAULT_CONFIDENCE, imgsz=640):
        height, width = frame.shape[:2]
        with self.lock:
            self._load()
            start = perf_counter()
            try:
                result = self.model.predict(
                    frame, conf=confidence, imgsz=imgsz, max_det=16, device=self.device,
                    half=self.device != "cpu", verbose=False,
                )[0]
                boxes = result.boxes.data.cpu().tolist() if result.boxes is not None else []
            except Exception as exc:
                logger.exception("Shuttlecock inference failed")
                raise RuntimeError("羽毛球识别失败，请检查算力或降低输入尺寸后重试") from exc
        candidates = filter_candidates(boxes, width, height, confidence)
        return {
            "model": self.weights.name,
            "width": width, "height": height,
            "detected": bool(candidates), "candidates": candidates,
            "inferenceMs": round((perf_counter() - start) * 1000, 1),
        }
