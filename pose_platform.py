import base64
from functools import lru_cache
import io
import threading
import time
from pathlib import Path

import local_runtime  # noqa: F401
from PIL import Image, UnidentifiedImageError

COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
COCO_LINKS = [
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12],
    [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 1],
    [0, 2], [1, 3], [2, 4],
]
MP_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]
MP_LINKS = [
    [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21],
    [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [11, 23],
    [12, 24], [23, 24], [23, 25], [25, 27], [27, 29], [29, 31],
    [24, 26], [26, 28], [28, 30], [30, 32],
]
HAND_LINKS = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
    [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]

VALID_IMGSZ = (320, 480, 640, 960)
MAX_IMAGE_BYTES = 10 * 1024 * 1024


class PoseEngine:
    def __init__(self, model_dir: Path, model_path=None):
        self.model_dir = Path(model_dir)
        self.model_path = Path(model_path) if model_path else next(
            iter(sorted(self.model_dir.glob("*-pose.pt"))), None
        )
        self.model = None
        self.load_error = None
        self.device = "cpu"
        self.half = False
        self.lock = threading.Lock()
        self.selected = "yolo"
        self.backends = {}
        self.mp_models = {}
        self.rtm_models = {}
        self._load_yolo()
        self._register_mediapipe()
        self._register_rtmlib()

    def _load_yolo(self):
        if not self.model_path:
            self.backends["yolo"] = self._entry("yolo", "YOLO COCO-17", False, "models 目录中未找到 *-pose.pt")
            return
        try:
            import torch
            from ultralytics import YOLO

            self.model = YOLO(str(self.model_path))
            if self.model.task != "pose":
                raise ValueError("所选权重不是姿态模型")
            if torch.cuda.is_available():
                self.device, self.half = 0, True
            self.backends["yolo"] = self._entry("yolo", "YOLO COCO-17", True, None)
        except Exception as exc:
            self.load_error = str(exc)
            self.model = None
            self.backends["yolo"] = self._entry("yolo", "YOLO COCO-17", False, self.load_error)

    def _register_mediapipe(self):
        try:
            import mediapipe as mp

            if not hasattr(mp, "solutions"):
                raise RuntimeError("当前 MediaPipe wheel 不包含 solutions API")
            self.backends["mp_pose"] = self._entry("mp_pose", "MediaPipe Pose 33", True, None)
            self.backends["mp_holistic"] = self._entry("mp_holistic", "MediaPipe Holistic（身体+双手）", True, None)
        except Exception as exc:
            reason = f"未安装/不可用：{exc}"
            self.backends["mp_pose"] = self._entry("mp_pose", "MediaPipe Pose 33", False, reason)
            self.backends["mp_holistic"] = self._entry("mp_holistic", "MediaPipe Holistic（身体+双手）", False, reason)

    def _register_rtmlib(self):
        try:
            import rtmlib  # noqa: F401
            import onnxruntime  # noqa: F401

            self.backends["rtm_body26"] = self._entry("rtm_body26", "RTMPose Halpe-26（身体+脚部）", True, None)
            self.backends["rtm_wholebody133"] = self._entry("rtm_wholebody133", "RTMW WholeBody-133（身体+手部）", True, None)
        except Exception as exc:
            reason = f"rtmlib/onnxruntime 不可用：{exc}"
            self.backends["rtm_body26"] = self._entry("rtm_body26", "RTMPose Halpe-26（身体+脚部）", False, reason)
            self.backends["rtm_wholebody133"] = self._entry("rtm_wholebody133", "RTMW WholeBody-133（身体+手部）", False, reason)

    @staticmethod
    def _entry(key, name, available, error):
        return {"id": key, "name": name, "available": available, "error": error}

    def release_accelerator(self):
        with self.lock:
            if self.model is not None and self.half and self.model.predictor is not None:
                self.model.to("cpu")
                self.model.predictor = None
            self.rtm_models.clear()

    def status(self):
        return {
            "available": any(item["available"] for item in self.backends.values()),
            "yoloAvailable": bool(self.backends.get("yolo", {}).get("available")),
            "selected": self.selected,
            "modelPath": str(self.model_path) if self.model_path else None,
            "device": "CUDA FP16" if self.half else "CPU FP32",
            "backends": list(self.backends.values()),
            "error": self.load_error,
        }

    def select(self, backend):
        if backend not in self.backends:
            raise ValueError("未知姿态后端")
        if not self.backends[backend]["available"]:
            raise RuntimeError(self.backends[backend]["error"] or "姿态后端不可用")
        self.selected = backend
        return self.status()

    def _load_rtm(self, backend):
        if backend in self.rtm_models:
            return
        from rtmlib import BodyWithFeet, Wholebody

        device = "cuda" if self._cuda_onnx_available() else "cpu"
        if backend == "rtm_body26":
            self.rtm_models[backend] = BodyWithFeet(mode="lightweight", backend="onnxruntime", device=device)
        else:
            self.rtm_models[backend] = Wholebody(mode="lightweight", backend="onnxruntime", device=device)

    @staticmethod
    def _cuda_onnx_available():
        try:
            import onnxruntime as ort

            return "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            return False

    @staticmethod
    def decode_bytes_to_bgr(raw_bytes: bytes):
        if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("invalid image: empty or exceeds 10 MB limit")
        try:
            import cv2
            import numpy as np

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                return bgr
        except Exception:
            pass
        try:
            import numpy as np

            rgb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
            return rgb[:, :, ::-1].copy()
        except (ValueError, UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"invalid image: {exc}") from exc

    @staticmethod
    def _decode_base64(encoded: str) -> bytes:
        try:
            raw = encoded.split(",", 1)[1] if "," in encoded else encoded
            return base64.b64decode(raw, validate=True)
        except Exception as exc:
            raise ValueError(f"invalid image: {exc}") from exc

    def infer_bytes(self, raw_bytes: bytes, confidence: float, imgsz: int):
        bgr = self.decode_bytes_to_bgr(raw_bytes)
        return self.infer_bgr(bgr, confidence, imgsz)

    def read_training_video(self, path):
        """Only called from the training worker, never while recording a sample."""
        import av
        import cv2

        rows = []
        with av.open(str(path)) as movie:
            for frame in movie.decode(video=0):
                bgr = frame.to_ndarray(format="bgr24")
                if frame.width > 640:
                    bgr = cv2.resize(bgr, (640, round(640 * frame.height / frame.width)))
                result = self.infer_bgr(bgr, 0.25, 640)
                if result["points"]:
                    rows.append({"tMs": round(frame.time * 1000, 3), "firstPerson": result["points"][0]})
        return rows

    def infer_bgr(self, bgr, confidence: float, imgsz: int):
        height, width = bgr.shape[:2]
        backend = self.selected
        if not self.backends[backend]["available"]:
            raise RuntimeError(self.backends[backend]["error"] or "pose model is unavailable")
        if backend == "yolo":
            return self._infer_yolo(bgr, width, height, confidence, imgsz)
        if backend.startswith("rtm_"):
            return self._infer_rtm(bgr, width, height, backend)
        return self._infer_mediapipe(bgr, width, height, backend)

    def infer_base64(self, encoded: str, confidence: float, imgsz: int):
        raw_bytes = self._decode_base64(encoded)
        return self.infer_bytes(raw_bytes, confidence, imgsz)

    def _infer_rtm(self, bgr, width: int, height: int, backend: str):
        self._load_rtm(backend)
        import numpy as np

        started = time.perf_counter()
        with self.lock:
            keypoints, scores = self.rtm_models[backend](bgr)
        people = []
        names, links = self._rtm_topology(backend)
        point_indices = list(range(26)) if backend == "rtm_body26" else list(range(23)) + list(range(91, 133))
        if keypoints is not None:
            for person_idx, coords in enumerate(np.asarray(keypoints)):
                if backend == "rtm_wholebody133":
                    coords = coords[point_indices]
                if len(coords) != len(names):
                    raise RuntimeError(f"{backend}: expected {len(names)} points, received {len(coords)}")
                person_scores = np.asarray(scores[person_idx]) if scores is not None else np.ones(len(coords))
                if backend == "rtm_wholebody133" and scores is not None:
                    person_scores = person_scores[point_indices]
                people.append([
                    {"name": names[i], "x": float(point[0]), "y": float(point[1]), "confidence": float(person_scores[i])}
                    for i, point in enumerate(coords)
                ])
        return self._response(
            width,
            height,
            people,
            names,
            links,
            round((time.perf_counter() - started) * 1000, 1),
            backend,
        )

    @staticmethod
    @lru_cache(maxsize=4)
    def _rtm_topology(backend: str):
        if backend == "rtm_body26":
            from rtmlib.visualization.skeleton.halpe26 import halpe26 as topology
        else:
            from rtmlib.visualization.skeleton.coco133 import coco133 as topology
        source_names = [
            topology["keypoint_info"][index]["name"]
            for index in range(len(topology["keypoint_info"]))
        ]
        name_to_idx = {name: idx for idx, name in enumerate(source_names)}
        keep = list(range(len(source_names)))
        if backend == "rtm_wholebody133":
            keep = list(range(23)) + list(range(91, 133))
        names = [source_names[index] for index in keep]
        remap = {source_index: display_index for display_index, source_index in enumerate(keep)}
        links = [
            [remap[name_to_idx[item["link"][0]]], remap[name_to_idx[item["link"][1]]]]
            for item in topology["skeleton_info"].values()
            if name_to_idx[item["link"][0]] in remap and name_to_idx[item["link"][1]] in remap
        ]
        return names, links

    def _infer_yolo(self, bgr, width: int, height: int, confidence: float, imgsz: int):
        started = time.perf_counter()
        with self.lock:
            result = self.model.predict(
                bgr,
                conf=confidence,
                imgsz=imgsz,
                device=self.device,
                half=self.half,
                verbose=False,
            )[0]
        inference_ms = round((time.perf_counter() - started) * 1000, 1)
        people = []
        if result.keypoints is not None:
            # Ultralytics caches the last xy/conf properties. Only allow the
            # cached object to retain CPU tensors between analysis sessions.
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
                    {"name": COCO_NAMES[i], "x": p[0], "y": p[1], "confidence": confs[i]}
                    for i, p in enumerate(coords)
                ])
        return self._response(width, height, people, COCO_NAMES, COCO_LINKS, inference_ms, "yolo")

    def _infer_mediapipe(self, bgr, width: int, height: int, backend: str):
        import cv2
        import mediapipe as mp

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        started = time.perf_counter()
        with self.lock:
            if backend == "mp_pose":
                if backend not in self.mp_models:
                    self.mp_models[backend] = mp.solutions.pose.Pose(
                        static_image_mode=True,
                        model_complexity=1,
                        enable_segmentation=False,
                        min_detection_confidence=0.5,
                    )
                result = self.mp_models[backend].process(rgb)
                landmarks = result.pose_landmarks.landmark if result.pose_landmarks else None
                names, links = MP_NAMES, MP_LINKS
                people = [self._landmarks(landmarks, width, height)] if landmarks else []
            else:
                if backend not in self.mp_models:
                    self.mp_models[backend] = mp.solutions.holistic.Holistic(
                        static_image_mode=True,
                        model_complexity=1,
                        refine_face_landmarks=False,
                        min_detection_confidence=0.5,
                    )
                result = self.mp_models[backend].process(rgb)
                names, links, people = self._holistic_people(result, width, height)
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        return self._response(width, height, people, names, links, elapsed, backend)

    @staticmethod
    def _landmarks(landmarks, width: int, height: int, prefix: str = ""):
        return [
            {
                "name": prefix + str(i),
                "x": item.x * width,
                "y": item.y * height,
                "confidence": 1.0 if prefix else float(item.visibility),
            }
            for i, item in enumerate(landmarks)
        ]

    def _holistic_people(self, result, width: int, height: int):
        if not result.pose_landmarks:
            return MP_NAMES, MP_LINKS, []
        body = self._landmarks(result.pose_landmarks.landmark, width, height)
        names = list(MP_NAMES)
        links = list(MP_LINKS)
        for side, hand in (("left_hand", result.left_hand_landmarks), ("right_hand", result.right_hand_landmarks)):
            if hand:
                offset = len(body)
                values = self._landmarks(hand.landmark, width, height, side + "_")
                body.extend(values)
                names.extend(point["name"] for point in values)
                links.extend([[a + offset, b + offset] for a, b in HAND_LINKS])
        return names, links, [body]

    def _response(self, width: int, height: int, people, names, links, inference_ms: float, backend: str):
        return {
            "detected": bool(people),
            "width": width,
            "height": height,
            "points": people,
            "keypointNames": names,
            "skeleton": links,
            "model": self.backends[backend]["name"],
            "backend": backend,
            "inferenceMs": inference_ms,
        }
