"""End-to-end Badminton Action Dataset, PyTorch Model Trainer, and Predictor.

Provides real, local, GPU/CPU-accelerated closed-loop ML capabilities:
1. Labeled multimodal dataset storage (Pose skeleton sequences + 50Hz BLE IMU).
2. Deterministic kinematic & inertial feature extraction (Pose-28 / IMU-26 / Fusion-54).
3. Background PyTorch MLP classifier training with live epoch telemetry & checkpointing.
4. Low-latency sliding-window badminton action inference.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

import numpy as np
from sample_quality import FILES, annotate, inspect_capture, selection, supports

logger = logging.getLogger("badminton.pipeline")
MODEL_NAMES = {"pose": "人体关节", "imu": "球拍 IMU", "fusion": "视频与球拍融合"}

DEFAULT_ACTION_LABELS: dict[str, str] = {
    "clear": "高远球",
    "smash": "杀球",
    "lift": "挑球",
    "drive": "平抽挡",
    "drop": "吊球/放网",
    "serve": "发球",
    "idle": "准备/站姿",
}

POSE_DIM = 28
IMU_DIM = 26
FUSION_DIM = POSE_DIM + IMU_DIM


def _find_pt(points: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    target = name.lower()
    for pt in points:
        if str(pt.get("name", "")).lower() == target and float(pt.get("confidence", 0)) >= 0.12:
            return pt
    return None


def _angle_deg(a: dict[str, Any] | None, b: dict[str, Any] | None, c: dict[str, Any] | None) -> float | None:
    if not (a and b and c):
        return None
    ax, ay = float(a["x"]), float(a["y"])
    bx, by = float(b["x"]), float(b["y"])
    cx, cy = float(c["x"]), float(c["y"])
    rad = math.atan2(cy - by, cx - bx) - math.atan2(ay - by, ax - bx)
    deg = abs(((math.degrees(rad)) + 360.0) % 360.0)
    return 360.0 - deg if deg > 180.0 else deg


def _stats4(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0, 0.0, 0.0]
    arr = np.asarray(values, dtype=np.float32)
    return [float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max())]


def _extract_pose_features(pose_frames: list[dict[str, Any]]) -> np.ndarray:
    joint_series: dict[str, list[float]] = {
        "left_elbow": [],
        "right_elbow": [],
        "left_knee": [],
        "right_knee": [],
        "left_shoulder": [],
        "right_shoulder": [],
    }
    wrist_rel_y: list[float] = []
    wrist_speeds: list[float] = []
    torso_leans: list[float] = []
    prev_wrist: tuple[float, float, float] | None = None

    for frame in pose_frames or []:
        pts = frame.get("firstPerson") or frame.get("points") or []
        if pts and isinstance(pts[0], list):
            pts = pts[0]
        if not pts:
            continue

        ls = _find_pt(pts, "left_shoulder")
        rs = _find_pt(pts, "right_shoulder")
        le = _find_pt(pts, "left_elbow")
        re = _find_pt(pts, "right_elbow")
        lw = _find_pt(pts, "left_wrist")
        rw = _find_pt(pts, "right_wrist")
        lh = _find_pt(pts, "left_hip")
        rh = _find_pt(pts, "right_hip")
        lk = _find_pt(pts, "left_knee")
        rk = _find_pt(pts, "right_knee")
        la = _find_pt(pts, "left_ankle")
        ra = _find_pt(pts, "right_ankle")

        for key, deg in (
            ("left_elbow", _angle_deg(ls, le, lw)),
            ("right_elbow", _angle_deg(rs, re, rw)),
            ("left_knee", _angle_deg(lh, lk, la)),
            ("right_knee", _angle_deg(rh, rk, ra)),
            ("left_shoulder", _angle_deg(lh, ls, le)),
            ("right_shoulder", _angle_deg(rh, rs, re)),
        ):
            if deg is not None:
                joint_series[key].append(deg / 180.0)

        # Normalize wrist motion by torso length for scale-invariance across camera distances
        torso_scale = 120.0
        if rs and rh:
            torso_scale = max(25.0, math.hypot(float(rs["x"]) - float(rh["x"]), float(rs["y"]) - float(rh["y"])))
            torso_leans.append((float(rs["x"]) - float(rh["x"])) / torso_scale)
        elif ls and lh:
            torso_scale = max(25.0, math.hypot(float(ls["x"]) - float(lh["x"]), float(ls["y"]) - float(lh["y"])))
            torso_leans.append((float(ls["x"]) - float(lh["x"])) / torso_scale)

        dom_wrist = rw or lw
        ref_shoulder = rs or ls
        if dom_wrist and ref_shoulder:
            rel_y = (float(ref_shoulder["y"]) - float(dom_wrist["y"])) / torso_scale
            wrist_rel_y.append(rel_y)
            t_ms = float(frame.get("tMs", 0.0))
            wx, wy = float(dom_wrist["x"]) / torso_scale, float(dom_wrist["y"]) / torso_scale
            if prev_wrist is not None:
                dt = max(0.016, (t_ms - prev_wrist[2]) / 1000.0) if t_ms > prev_wrist[2] else 0.05
                wrist_speeds.append(min(25.0, math.hypot(wx - prev_wrist[0], wy - prev_wrist[1]) / dt))
            prev_wrist = (wx, wy, t_ms)

    feats: list[float] = []
    for key in ("left_elbow", "right_elbow", "left_knee", "right_knee", "left_shoulder", "right_shoulder"):
        feats.extend(_stats4(joint_series[key]))

    wrist_range = float(max(wrist_rel_y) - min(wrist_rel_y)) if len(wrist_rel_y) >= 2 else 0.0
    wrist_spd_mean = float(np.mean(wrist_speeds)) if wrist_speeds else 0.0
    wrist_spd_max = float(np.max(wrist_speeds)) if wrist_speeds else 0.0
    torso_mean = float(np.mean(torso_leans)) if torso_leans else 0.0
    feats.extend([wrist_range, wrist_spd_mean, wrist_spd_max, torso_mean])

    vec = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_imu_features(imu_samples: list[dict[str, Any]]) -> np.ndarray:
    if not imu_samples:
        return np.zeros(IMU_DIM, dtype=np.float32)

    axes_mat = []
    a_mags = []
    g_mags = []
    for s in imu_samples:
        acc = s.get("a") or s.get("acceleration_m_s2")
        gyro = s.get("g") or s.get("angular_velocity_rad_s")
        if not acc or len(acc) != 3:
            acc = [
                float(s.get("ax", 0.0)) * 9.80665 / 16384.0,
                float(s.get("ay", 0.0)) * 9.80665 / 16384.0,
                float(s.get("az", 0.0)) * 9.80665 / 16384.0,
            ]
        if not gyro or len(gyro) != 3:
            gyro = [
                math.radians(float(s.get("gx", 0.0)) / 131.0),
                math.radians(float(s.get("gy", 0.0)) / 131.0),
                math.radians(float(s.get("gz", 0.0)) / 131.0),
            ]
        row = [float(acc[0]), float(acc[1]), float(acc[2]), float(gyro[0]), float(gyro[1]), float(gyro[2])]
        axes_mat.append(row)

        a_mag = s.get("aMagG") if s.get("aMagG") is not None else s.get("accel_magnitude_g")
        if a_mag is None:
            a_mag = math.hypot(row[0], row[1], row[2]) / 9.80665
        g_mag = s.get("gMagDps") if s.get("gMagDps") is not None else s.get("gyro_magnitude_dps")
        if g_mag is None:
            g_mag = math.degrees(math.hypot(row[3], row[4], row[5]))
        a_mags.append(float(a_mag))
        g_mags.append(float(g_mag))

    arr = np.asarray(axes_mat, dtype=np.float32)
    feats: list[float] = []
    for col in range(6):
        c = arr[:, col]
        feats.extend([float(c.mean()), float(c.std()), float(np.max(np.abs(c)))])

    am = np.asarray(a_mags, dtype=np.float32)
    gm = np.asarray(g_mags, dtype=np.float32)
    feats.extend([float(am.mean()), float(am.std()), float(am.max()), float(np.mean(am * am))])
    feats.extend([float(gm.mean()), float(gm.std()), float(gm.max()), float(np.mean(gm * gm)) / 10000.0])

    vec = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_sequence_features(
    pose_frames: list[dict[str, Any]],
    imu_samples: list[dict[str, Any]],
    modality: str = "fusion",
) -> np.ndarray:
    if modality == "pose":
        return _extract_pose_features(pose_frames)
    if modality == "imu":
        return _extract_imu_features(imu_samples)
    return np.concatenate([_extract_pose_features(pose_frames), _extract_imu_features(imu_samples)], axis=0)


class DatasetStore:
    def __init__(self, dataset_dir: Path, *, capture_dir=None, pose_reader=None):
        self.dir = Path(dataset_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.capture_dir = Path(capture_dir) if capture_dir else self.dir / "采集"
        self.pose_reader = pose_reader
        self.index_path = self.dir / "index.json"
        self._lock = threading.RLock()
        self._records: list[dict[str, Any]] = self._load_index()
        self.review_path = self.dir / "reviews.json"
        self._reviews = json.loads(self.review_path.read_text(encoding="utf-8-sig")) if self.review_path.exists() else {}
        self._quality = {}
        for record in self._records:
            if record.get("rawFolder"):
                self._quality[record["id"]] = inspect_capture(self.capture_dir / record["rawFolder"], record)

    def _annotated(self, record):
        key = record["id"]
        annotated = annotate(record, self._quality.get(key, {}), self._reviews.get(key, {}))
        if record.get("rawFolder") and not annotated.get("skeletonOnly"):
            if (self.capture_dir / record["rawFolder"] / "pose.json").is_file():
                annotated["skeletonOnly"] = True
        return annotated

    def skeleton_candidates(self, sample_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            records = list(self._records)
        out: list[dict[str, Any]] = []
        for rec in records:
            if sample_id is not None and rec["id"] != sample_id:
                continue
            if not rec.get("rawFolder") or rec.get("modality") == "imu":
                continue
            folder = self.capture_dir / rec["rawFolder"]
            if rec.get("skeletonOnly") or (folder / "pose.json").is_file():
                continue
            if not (folder / "video.mp4").is_file():
                continue
            out.append(dict(rec))
        return out

    def mark_skeleton_only(self, sample_id: str, pose_frames_count: int):
        with self._lock:
            rec = next((r for r in self._records if r["id"] == sample_id), None)
            if rec is None:
                return
            rec["skeletonOnly"] = True
            rec["poseFramesCount"] = int(pose_frames_count)
            self._save_index()
            if rec.get("rawFolder"):
                self._quality[sample_id] = inspect_capture(self.capture_dir / rec["rawFolder"], rec)

    def set_review(self, sample_id, decision, modality=None):
        if decision not in ("auto", "include", "exclude"):
            raise ValueError("无效的训练选择")
        with self._lock:
            record = next((r for r in self._records if r["id"] == sample_id), None)
            if record is None:
                raise KeyError(sample_id)
            reviews = dict(self._reviews)
            entry = dict(reviews.get(sample_id, {}))
            if modality:
                if not supports(record, modality):
                    raise ValueError("此样本不支持所选训练类型")
                targets = dict(entry.get("targets", {}))
                if decision == "auto":
                    targets.pop(modality, None)
                else:
                    targets[modality] = decision
                if targets:
                    entry["targets"] = targets
                else:
                    entry.pop("targets", None)
            else:
                # A whole-sample decision supersedes individual selections.
                entry = {} if decision == "auto" else {"decision": decision}
            if entry:
                reviews[sample_id] = entry
            else:
                reviews.pop(sample_id, None)
            tmp = self.review_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.review_path)
            self._reviews = reviews

    def capture_file(self, sample_id, filename):
        with self._lock:
            rec = next((r for r in self._records if r["id"] == sample_id), None)
        if not rec or not rec.get("rawFolder") or filename not in FILES.get(rec.get("modality", "fusion"), ()):
            return None
        path = (self.capture_dir / rec["rawFolder"] / filename).resolve()
        return path if path.is_relative_to(self.capture_dir.resolve()) and path.is_file() else None

    def _load_index(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception as exc:
            logger.warning("Failed to load dataset index: %s", exc)
        return []

    def _save_index(self):
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._records, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def publish_capture(self, staging: Path, stem: str, meta: dict):
        """Allocate a global number across labels and modes, then publish atomically."""
        quality = inspect_capture(staging, meta)
        if quality.get("invalid"):
            raise ValueError("样本校验失败，请检查设备是否切换或数据不完整")
        with self._lock:
            numbers = [int(match[1]) for item in self.capture_dir.iterdir()
                       if item.is_dir() and not item.name.startswith(".pending-")
                       and (match := re.search(r"(\d{3,})$", item.name))]
            serial = max(numbers + [r.get("serial", 0) for r in self._records], default=0) + 1
            name = f"{stem}{serial:03d}"
            folder = self.capture_dir / name
            if folder.exists():
                raise ValueError("采集目录已存在，请重试")
            record = {**meta, "id": f"raw-{uuid.uuid4().hex}", "rawFolder": name, "serial": serial}
            staging.rename(folder)
            self._records.insert(0, record)
            try:
                self._save_index()
            except Exception:
                self._records.pop(0)
                # The verified originals remain available even on an index failure.
                raise RuntimeError(f"原始文件已保存至 {folder}，但写入训练集索引失败")
            self._quality[record["id"]] = quality
            return self._annotated(record)

    def _raw_payload(self, meta, include_pose=False, include_imu=True):
        from raw_capture import read_imu

        folder = self.capture_dir / meta["rawFolder"]
        imu, pose = [], []
        if include_imu and supports(meta, "imu"):
            standalone = meta.get("modality") == "imu"
            imu = list(read_imu(folder / ("imu.csv" if standalone else "frames.csv"),
                                meta["imuOriginMs" if standalone else "frameOriginMs"]))
            if not imu or len(imu) != meta["imuSamplesCount"]:
                raise ValueError("传感器包数异常")
        if include_pose and supports(meta, "pose"):
            pose_cache = folder / "pose.json"
            if pose_cache.is_file():
                pose = json.loads(pose_cache.read_text(encoding="utf-8"))
            else:
                if not self.pose_reader:
                    raise RuntimeError("未配置离线姿态引擎")
                pose = self.pose_reader(folder / "video.mp4")
            if not pose:
                raise ValueError("视频中未检测到人体")
        return {**meta, "imu": imu, "pose": pose}

    def add_sample(
        self,
        label: str,
        label_name: str,
        pose_frames: list[dict[str, Any]],
        imu_samples: list[dict[str, Any]],
        duration_sec: float,
        note: str = "",
    ) -> dict[str, Any]:
        clean_label = str(label or "").strip().lower()
        if not clean_label:
            raise ValueError("动作标签不能为空")
        if not pose_frames and not imu_samples:
            raise ValueError("样本缺少有效的视觉骨骼帧或 IMU 传感数据，请先开启摄像头或连接蓝牙")

        sample_id = f"smp-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        friendly = str(label_name or DEFAULT_ACTION_LABELS.get(clean_label, clean_label)).strip()

        has_pose = bool(pose_frames)
        has_imu = bool(imu_samples)
        modality = "fusion" if (has_pose and has_imu) else ("pose" if has_pose else "imu")

        peak_accel_g = max(
            (float(s.get("aMagG") or s.get("accel_magnitude_g") or 0.0) for s in (imu_samples or [])),
            default=0.0,
        )
        peak_gyro_dps = max(
            (float(s.get("gMagDps") or s.get("gyro_magnitude_dps") or 0.0) for s in (imu_samples or [])),
            default=0.0,
        )

        features = {}
        if has_pose:
            features["pose"] = _extract_pose_features(pose_frames).tolist()
        if has_imu:
            features["imu"] = _extract_imu_features(imu_samples).tolist()

        meta = {
            "id": sample_id,
            "label": clean_label,
            "labelName": friendly,
            "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "durationSec": round(max(0.1, float(duration_sec or 0.1)), 2),
            "modality": modality,
            "poseFramesCount": len(pose_frames or []),
            "imuSamplesCount": len(imu_samples or []),
            "peakAccelG": round(peak_accel_g, 2),
            "peakGyroDps": round(peak_gyro_dps, 1),
            "note": str(note or "").strip()[:120],
        }

        payload = {
            **meta,
            "features": features,
            "pose": pose_frames or [],
            "imu": imu_samples or [],
        }

        with self._lock:
            (self.dir / f"{sample_id}.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            self._records.insert(0, meta)
            self._save_index()
        return meta

    def delete_sample(self, sample_id: str) -> bool:
        with self._lock:
            before = len(self._records)
            self._records = [r for r in self._records if r["id"] != sample_id]
            if len(self._records) == before:
                return False
            self._save_index()
            sample_file = self.dir / f"{sample_id}.json"
            if sample_file.exists():
                sample_file.unlink(missing_ok=True)
            return True

    def training_candidates(self, modality):
        with self._lock:
            return [r for r in self._records if supports(r, modality) and
                    selection(r, self._quality.get(r["id"], {}), self._reviews.get(r["id"], {}),
                              modality)["trainingStatus"] == "ready"]

    def load_training_rows(self, modality: str, candidates=None) -> list[tuple[str, str, np.ndarray]]:
        rows: list[tuple[str, str, np.ndarray]] = []
        metas = self.training_candidates(modality) if candidates is None else candidates
        for meta in metas:
            if not supports(meta, modality):
                continue
            path = self.dir / f"{meta['id']}.json"
            if not meta.get("rawFolder") and not path.exists():
                continue
            try:
                raw = (self._raw_payload(meta, include_pose=modality != "imu", include_imu=modality != "pose")
                       if meta.get("rawFolder")
                       else json.loads(path.read_text(encoding="utf-8")))
                feats = raw.get("features") or {}
                parts = []
                for key, extract in (("pose", _extract_pose_features), ("imu", _extract_imu_features)):
                    if modality not in ("fusion", key):
                        continue
                    if not raw.get(key):
                        raise ValueError(f"样本缺少 {MODEL_NAMES[key]} 数据")
                    parts.append(np.asarray(feats.get(key) or extract(raw[key]), dtype=np.float32))
                vec = np.concatenate(parts)
                rows.append((meta["label"], meta["labelName"], vec))
            except Exception as exc:
                logger.warning("Skipping corrupt dataset sample %s: %s", meta["id"], exc)
        return rows

    @staticmethod
    def _counts(records, target=None):
        counts = {"ready": 0, "review": 0, "excluded": 0}
        class_counts: dict[str, dict[str, Any]] = {}
        modality_counts = {"fusion": 0, "pose": 0, "imu": 0}
        for rec in records:
            lbl = rec["label"]
            if lbl not in class_counts:
                class_counts[lbl] = {"label": lbl, "name": rec["labelName"], "count": 0, "ready": 0}
            class_counts[lbl]["count"] += 1
            state = rec["byModality"][target] if target else rec
            counts[state["trainingStatus"]] += 1
            if state["trainingStatus"] == "ready":
                class_counts[lbl]["ready"] += 1
            mod = rec.get("modality", "pose")
            if mod in modality_counts:
                modality_counts[mod] += 1

        distinct_classes = len(class_counts)
        total = len(records)
        active_classes = sum(c["ready"] > 0 for c in class_counts.values())
        ready = active_classes >= 2 and counts["ready"] >= 4
        msg = f"已选 {active_classes} 类 / {counts['ready']} 条，待复核和已排除的样本不参加训练。"
        if not ready:
            msg += "至少需 2 类动作、合计 4 条样本。"

        return {
            "total": total,
            "distinctClasses": distinct_classes,
            "trainingCounts": counts,
            "classCounts": sorted(class_counts.values(), key=lambda x: (-x["count"], x["label"])),
            "modalityCounts": modality_counts,
            "readiness": {"ready": ready, "minClasses": 2, "minSamples": 4, "message": msg},
        }

    def summary(self) -> dict[str, Any]:
        with self._lock:
            records = [self._annotated(r) for r in self._records]
        groups = {m: self._counts([r for r in records if m in r["byModality"]], m) for m in FILES}
        return {
            **self._counts(records),
            # Older clients default to fusion. Never count unrelated single-stream
            # samples towards the minimum for a paired training job.
            "readiness": groups["fusion"]["readiness"],
            "trainingByModality": groups,
            "captureDir": str(self.capture_dir),
            "defaultLabels": [{"label": k, "name": v} for k, v in DEFAULT_ACTION_LABELS.items()],
            "samples": records,
        }

    def export_all(self) -> dict[str, Any]:
        with self._lock:
            metas = list(self._records)
        items = []
        for meta in metas:
            if meta.get("rawFolder"):
                try:
                    items.append(self._raw_payload(meta))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    logger.warning("Cannot export sensor data for %s: %s", meta["id"], exc)
                    items.append({**meta, "imu": [], "pose": [], "imuUnavailable": True})
                continue
            path = self.dir / f"{meta['id']}.json"
            if path.exists():
                try:
                    items.append(json.loads(path.read_text(encoding="utf-8")))
                except Exception:
                    pass
        return {"exportedAt": time.strftime("%Y-%m-%dT%H:%M:%S"), "count": len(items), "samples": items}


def _build_mlp(in_dim: int, hidden_dim: int, num_classes: int):
    import torch.nn as nn

    h2 = max(16, hidden_dim // 2)
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Dropout(0.18),
        nn.Linear(hidden_dim, h2),
        nn.LayerNorm(h2),
        nn.SiLU(),
        nn.Linear(h2, num_classes),
    )


class ActionModelManager:
    def __init__(self, models_dir: Path, dataset: DatasetStore):
        self.dir = Path(models_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.dir / "registry.json"
        self.dataset = dataset
        self._lock = threading.RLock()
        self._registry: dict[str, Any] = self._load_registry()
        self._active_bundles: dict[str, dict[str, Any]] = {}
        self._train_thread: threading.Thread | None = None
        self._training_state: dict[str, Any] = {
            "status": "idle",
            "modelName": "",
            "modality": "fusion",
            "device": "cpu",
            "epoch": 0,
            "totalEpochs": 0,
            "progress": 0,
            "loss": None,
            "trainAcc": None,
            "valAcc": None,
            "valNote": "",
            "elapsedSec": 0.0,
            "history": [],
            "modelId": None,
            "error": "",
        }
        # Legacy registries have only activeId. Keep that model as the default.
        default = self._registry.get("activeId")
        selected = self._registry.get("activeIds", {})
        for meta in self._registry["models"]:
            mode = meta["modality"]
            if selected.get(mode, default) == meta["id"]:
                self._load_active_checkpoint(meta["id"], mode)
        self._sync_active_ids(default)

    def _sync_active_ids(self, preferred=None):
        ids = {key: b["id"] for key, b in self._active_bundles.items()}
        self._registry["activeIds"] = ids
        self._registry["activeId"] = preferred if preferred in ids.values() else next(iter(ids.values()), None)

    def _load_registry(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"activeId": None, "models": []}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "models" in data:
                return data
        except Exception as exc:
            logger.warning("Failed to load action model registry: %s", exc)
        return {"activeId": None, "models": []}

    def _save_registry(self):
        self.registry_path.write_text(json.dumps(self._registry, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_active_checkpoint(self, model_id: str, mode: str) -> bool:
        ckpt_path = self.dir / f"{model_id}.pt"
        if not ckpt_path.exists():
            return False
        try:
            import torch

            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            if ckpt["modality"] != mode or int(ckpt["in_dim"]) != {"imu": IMU_DIM, "pose": POSE_DIM, "fusion": FUSION_DIM}[mode]:
                raise ValueError("模型类型或输入维度不一致")
            net = _build_mlp(int(ckpt["in_dim"]), int(ckpt["hidden_dim"]), len(ckpt["classes"]))
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self._active_bundles[mode] = {
                "id": model_id,
                "name": ckpt["model_name"],
                "modality": ckpt["modality"],
                "classes": ckpt["classes"],
                "labelNames": ckpt["label_names"],
                "mean": np.asarray(ckpt["mean"], dtype=np.float32),
                "std": np.asarray(ckpt["std"], dtype=np.float32),
                "net": net,
            }
            return True
        except Exception as exc:
            logger.warning("Failed to load action checkpoint %s: %s", model_id, exc)
            return False

    def list_models(self) -> dict[str, Any]:
        with self._lock:
            active_id = self._registry.get("activeId")
            models = list(self._registry.get("models", []))
            active_meta = next((m for m in models if m["id"] == active_id), None)
            return {
                "activeId": active_id,
                "activeIds": dict(self._registry["activeIds"]),
                "activeModel": active_meta,
                "models": models,
            }

    def activate_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            meta = next((m for m in self._registry["models"] if m["id"] == model_id), None)
            if not meta:
                raise ValueError("未找到指定的动作模型")
            if not self._load_active_checkpoint(model_id, meta["modality"]):
                raise RuntimeError("模型权重文件缺失或损坏，无法激活")
            self._sync_active_ids(model_id)
            self._save_registry()
        return self.list_models()

    def delete_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            models = self._registry.get("models", [])
            new_models = [m for m in models if m["id"] != model_id]
            if len(new_models) == len(models):
                raise ValueError("未找到指定的动作模型")
            self._registry["models"] = new_models
            default = self._registry.get("activeId")
            mode = next(m["modality"] for m in models if m["id"] == model_id)
            if self._registry["activeIds"].get(mode) == model_id:
                self._active_bundles.pop(mode, None)
                for other in new_models:
                    if other["modality"] == mode and self._load_active_checkpoint(other["id"], mode):
                        if default == model_id:
                            default = other["id"]
                        break
                self._sync_active_ids(default)
            self._save_registry()
            (self.dir / f"{model_id}.pt").unlink(missing_ok=True)
        return self.list_models()

    def training_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._training_state)

    def start_training(
        self,
        model_name: str = "",
        modality: str = "fusion",
        epochs: int = 60,
        lr: float = 0.003,
        hidden_dim: int = 128,
    ) -> dict[str, Any]:
        if modality not in ("fusion", "pose", "imu"):
            raise ValueError("modality 必须为 fusion / pose / imu")
        epochs = max(10, min(int(epochs), 300))
        lr = max(1e-4, min(float(lr), 0.1))
        hidden_dim = max(32, min(int(hidden_dim), 256))

        with self._lock:
            if self._training_state["status"] == "running":
                raise RuntimeError("已有训练任务正在进行，请等待当前训练完成")

        candidates = self.dataset.training_candidates(modality)
        distinct = {r["label"] for r in candidates}
        if len(distinct) < 2 or len(candidates) < 4:
            raise ValueError(
                f"当前「{MODEL_NAMES[modality]}」有效样本不足（已选 {len(distinct)} 类 / {len(candidates)} 条），"
                "至少需要 2 类动作、合计 ≥ 4 条样本才可启动训练"
            )

        clean_name = (model_name or "").strip() or f"{MODEL_NAMES[modality]}-{time.strftime('%m%d-%H%M')}"
        with self._lock:
            if self._training_state["status"] == "running":
                raise RuntimeError("已有训练任务正在进行，请等待当前训练完成")
            self._training_state = {
                "status": "running",
                "preparing": True,
                "modelName": clean_name,
                "modality": modality,
                "device": "初始化中",
                "epoch": 0,
                "totalEpochs": epochs,
                "progress": 0,
                "loss": None,
                "trainAcc": None,
                "valAcc": None,
                "valNote": "",
                "elapsedSec": 0.0,
                "history": [],
                "modelId": None,
                "error": "",
            }

        self._train_thread = threading.Thread(
            target=self._run_training_job,
            args=(clean_name, modality, epochs, lr, hidden_dim, candidates),
            name="action-trainer",
            daemon=True,
        )
        self._train_thread.start()
        return self.training_status()

    def _run_training_job(
        self,
        model_name: str,
        modality: str,
        epochs: int,
        lr: float,
        hidden_dim: int,
        candidates: list[dict],
    ):
        started = time.perf_counter()
        try:
            import torch
            import torch.nn as nn

            rows = self.dataset.load_training_rows(modality, candidates)
            if len({r[0] for r in rows}) < 2 or len(rows) < 4:
                hint = {"imu": "球拍数据", "pose": "视频中是否有人体入镜及姿态引擎状态",
                        "fusion": "原视频、人体入镜和 IMU 数据"}[modality]
                raise ValueError(f"提取后有效样本不足，请检查{hint}")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with self._lock:
                self._training_state["preparing"] = False
                self._training_state["device"] = "CUDA" if device.type == "cuda" else "CPU"

            classes = sorted({r[0] for r in rows})
            label_names = {r[0]: r[1] for r in rows}
            class_to_idx = {c: i for i, c in enumerate(classes)}

            # Deterministic stratified train/val split
            rng = np.random.default_rng(42)
            train_idx: list[int] = []
            val_idx: list[int] = []
            for cls in classes:
                indices = [i for i, r in enumerate(rows) if r[0] == cls]
                rng.shuffle(indices)
                if len(indices) >= 2:
                    n_val = max(1, int(round(len(indices) * 0.2)))
                    val_idx.extend(indices[:n_val])
                    train_idx.extend(indices[n_val:])
                else:
                    train_idx.extend(indices)

            val_note = "" if val_idx else "每类样本 ≥ 2 条时将自动切分独立验证集"
            X_all = np.stack([r[2] for r in rows], axis=0).astype(np.float32)
            y_all = np.asarray([class_to_idx[r[0]] for r in rows], dtype=np.int64)

            X_train = X_all[train_idx]
            y_train = y_all[train_idx]
            mean = X_train.mean(axis=0)
            std = X_train.std(axis=0)
            std = np.where(std < 1e-5, 1.0, std)

            X_train_n = (X_train - mean) / std
            Xt = torch.from_numpy(X_train_n).to(device)
            yt = torch.from_numpy(y_train).to(device)

            if val_idx:
                Xv = torch.from_numpy((X_all[val_idx] - mean) / std).to(device)
                yv = torch.from_numpy(y_all[val_idx]).to(device)
            else:
                Xv, yv = None, None

            torch.manual_seed(42)
            net = _build_mlp(X_train.shape[1], hidden_dim, len(classes)).to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
            criterion = nn.CrossEntropyLoss()

            history: list[dict[str, Any]] = []
            final_loss = 0.0
            final_train_acc = 0.0
            final_val_acc: float | None = None

            for epoch in range(1, epochs + 1):
                net.train()
                optimizer.zero_grad()
                logits = net(Xt)
                loss = criterion(logits, yt)
                loss.backward()
                optimizer.step()

                net.eval()
                with torch.no_grad():
                    train_preds = net(Xt).argmax(dim=1)
                    train_acc = float((train_preds == yt).float().mean().item()) * 100.0
                    val_acc = None
                    if Xv is not None and yv is not None:
                        val_preds = net(Xv).argmax(dim=1)
                        val_acc = float((val_preds == yv).float().mean().item()) * 100.0

                final_loss = round(float(loss.item()), 4)
                final_train_acc = round(train_acc, 1)
                final_val_acc = round(val_acc, 1) if val_acc is not None else None

                history.append({
                    "epoch": epoch,
                    "loss": final_loss,
                    "trainAcc": final_train_acc,
                    "valAcc": final_val_acc,
                })
                with self._lock:
                    self._training_state.update({
                        "epoch": epoch,
                        "progress": int(round(epoch * 100 / epochs)),
                        "loss": final_loss,
                        "trainAcc": final_train_acc,
                        "valAcc": final_val_acc,
                        "valNote": val_note,
                        "elapsedSec": round(time.perf_counter() - started, 2),
                        "history": history[-120:],
                    })

            # Save checkpoint to disk
            model_id = f"act-{int(time.time())}-{uuid.uuid4().hex[:6]}"
            cpu_state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            ckpt = {
                "model_id": model_id,
                "model_name": model_name,
                "modality": modality,
                "in_dim": int(X_train.shape[1]),
                "hidden_dim": int(hidden_dim),
                "classes": classes,
                "label_names": label_names,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "state_dict": cpu_state,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            torch.save(ckpt, str(self.dir / f"{model_id}.pt"))

            meta = {
                "id": model_id,
                "name": model_name,
                "modality": modality,
                "classes": classes,
                "labelNames": label_names,
                "sampleCount": len(rows),
                "epochs": epochs,
                "hiddenDim": hidden_dim,
                "trainAcc": final_train_acc,
                "valAcc": final_val_acc,
                "loss": final_loss,
                "device": "CUDA" if device.type == "cuda" else "CPU",
                "createdAt": ckpt["created_at"],
            }

            with self._lock:
                if not self._load_active_checkpoint(model_id, modality):
                    raise RuntimeError("无法载入新训练的模型")
                self._registry["models"].insert(0, meta)
                self._sync_active_ids(model_id)
                self._save_registry()
                self._training_state.update({
                    "status": "completed",
                    "progress": 100,
                    "modelId": model_id,
                    "elapsedSec": round(time.perf_counter() - started, 2),
                })

        except Exception as exc:
            logger.exception("Action model training failed")
            with self._lock:
                self._training_state.update({
                    "status": "failed",
                    "error": str(exc),
                    "elapsedSec": round(time.perf_counter() - started, 2),
                })

    def predict(
        self,
        pose_frames: list[dict[str, Any]],
        imu_samples: list[dict[str, Any]],
        modality: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if modality is None:
                modality = next((m for m, mid in self._registry["activeIds"].items()
                                 if mid == self._registry["activeId"]), None)
            bundle = self._active_bundles.get(modality)
        if bundle is None:
            return {
                "mode": "no_model",
                "ready": False,
                "message": "尚未部署自定义羽球动作模型，请先在「01 数据采集」采集样本并在「02 模型训练」完成训练",
                "probabilities": [],
            }

        if (modality != "imu" and not pose_frames) or (modality != "pose" and not imu_samples):
            return {"mode": "missing_input", "ready": False, "modality": modality,
                    "message": "等待所选模型需要的输入", "probabilities": []}
        import torch

        started = time.perf_counter()
        vec = extract_sequence_features(pose_frames, imu_samples, modality=modality)
        normed = (vec - bundle["mean"]) / bundle["std"]
        with torch.no_grad():
            logits = bundle["net"](torch.from_numpy(normed).unsqueeze(0))
            probs = torch.softmax(logits, dim=1)[0].tolist()

        ranked = sorted(
            [
                {
                    "label": cls,
                    "name": bundle["labelNames"].get(cls, cls),
                    "score": round(float(score), 4),
                }
                for cls, score in zip(bundle["classes"], probs)
            ],
            key=lambda x: -x["score"],
        )
        top = ranked[0]
        return {
            "mode": "trained_model",
            "ready": True,
            "modelId": bundle["id"],
            "modelName": bundle["name"],
            "modality": bundle["modality"],
            "predictedLabel": top["label"],
            "predictedName": top["name"],
            "confidence": top["score"],
            "probabilities": ranked,
            "inferenceMs": round((time.perf_counter() - started) * 1000, 2),
        }
