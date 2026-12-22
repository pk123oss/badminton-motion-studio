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
import threading
import time
from typing import Any
import uuid

import numpy as np

logger = logging.getLogger("badminton.pipeline")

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
    def __init__(self, dataset_dir: Path):
        self.dir = Path(dataset_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self._lock = threading.RLock()
        self._records: list[dict[str, Any]] = self._load_index()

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
        self.index_path.write_text(json.dumps(self._records, ensure_ascii=False, indent=2), encoding="utf-8")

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

        pose_vec = _extract_pose_features(pose_frames).tolist()
        imu_vec = _extract_imu_features(imu_samples).tolist()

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
            "features": {"pose": pose_vec, "imu": imu_vec},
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

    def load_training_rows(self, modality: str) -> list[tuple[str, str, np.ndarray]]:
        rows: list[tuple[str, str, np.ndarray]] = []
        with self._lock:
            metas = list(self._records)
        for meta in metas:
            if modality == "pose" and meta.get("poseFramesCount", 0) == 0:
                continue
            if modality == "imu" and meta.get("imuSamplesCount", 0) == 0:
                continue
            path = self.dir / f"{meta['id']}.json"
            if not path.exists():
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                feats = raw.get("features") or {}
                pose_v = np.asarray(feats.get("pose") or _extract_pose_features(raw.get("pose", [])), dtype=np.float32)
                imu_v = np.asarray(feats.get("imu") or _extract_imu_features(raw.get("imu", [])), dtype=np.float32)
                if modality == "pose":
                    vec = pose_v
                elif modality == "imu":
                    vec = imu_v
                else:
                    vec = np.concatenate([pose_v, imu_v], axis=0)
                rows.append((meta["label"], meta["labelName"], vec))
            except Exception as exc:
                logger.warning("Skipping corrupt dataset sample %s: %s", meta["id"], exc)
        return rows

    def summary(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._records)
        class_counts: dict[str, dict[str, Any]] = {}
        modality_counts = {"fusion": 0, "pose": 0, "imu": 0}
        for rec in records:
            lbl = rec["label"]
            if lbl not in class_counts:
                class_counts[lbl] = {"label": lbl, "name": rec["labelName"], "count": 0}
            class_counts[lbl]["count"] += 1
            mod = rec.get("modality", "pose")
            if mod in modality_counts:
                modality_counts[mod] += 1

        distinct_classes = len(class_counts)
        total = len(records)
        ready = distinct_classes >= 2 and total >= 4
        if ready:
            msg = f"数据集就绪：{distinct_classes} 类羽毛球动作，共 {total} 条样本，可立即启动训练"
        else:
            msg = f"当前已采集 {distinct_classes} 类 / {total} 条样本（至少需 2 类动作、合计 ≥ 4 条样本方可训练）"

        return {
            "total": total,
            "distinctClasses": distinct_classes,
            "classCounts": sorted(class_counts.values(), key=lambda x: (-x["count"], x["label"])),
            "modalityCounts": modality_counts,
            "defaultLabels": [{"label": k, "name": v} for k, v in DEFAULT_ACTION_LABELS.items()],
            "readiness": {"ready": ready, "minClasses": 2, "minSamples": 4, "message": msg},
            "samples": records,
        }

    def export_all(self) -> dict[str, Any]:
        with self._lock:
            metas = list(self._records)
        items = []
        for meta in metas:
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
        self._active_bundle: dict[str, Any] | None = None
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
        if self._registry.get("activeId"):
            self._load_active_checkpoint(self._registry["activeId"])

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

    def _load_active_checkpoint(self, model_id: str | None):
        if not model_id:
            self._active_bundle = None
            return
        ckpt_path = self.dir / f"{model_id}.pt"
        if not ckpt_path.exists():
            self._active_bundle = None
            return
        try:
            import torch

            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            net = _build_mlp(int(ckpt["in_dim"]), int(ckpt["hidden_dim"]), len(ckpt["classes"]))
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self._active_bundle = {
                "id": model_id,
                "name": ckpt["model_name"],
                "modality": ckpt["modality"],
                "classes": ckpt["classes"],
                "labelNames": ckpt["label_names"],
                "mean": np.asarray(ckpt["mean"], dtype=np.float32),
                "std": np.asarray(ckpt["std"], dtype=np.float32),
                "net": net,
            }
        except Exception as exc:
            logger.warning("Failed to load action checkpoint %s: %s", model_id, exc)
            self._active_bundle = None

    def list_models(self) -> dict[str, Any]:
        with self._lock:
            active_id = self._registry.get("activeId")
            models = list(self._registry.get("models", []))
            active_meta = next((m for m in models if m["id"] == active_id), None)
            return {
                "activeId": active_id,
                "activeModel": active_meta,
                "models": models,
            }

    def activate_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            exists = any(m["id"] == model_id for m in self._registry.get("models", []))
            if not exists:
                raise ValueError("未找到指定的动作模型")
            self._load_active_checkpoint(model_id)
            if self._active_bundle is None:
                raise RuntimeError("模型权重文件缺失或损坏，无法激活")
            self._registry["activeId"] = model_id
            self._save_registry()
        return self.list_models()

    def delete_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            models = self._registry.get("models", [])
            new_models = [m for m in models if m["id"] != model_id]
            if len(new_models) == len(models):
                raise ValueError("未找到指定的动作模型")
            self._registry["models"] = new_models
            if self._registry.get("activeId") == model_id:
                next_id = new_models[0]["id"] if new_models else None
                self._registry["activeId"] = next_id
                self._load_active_checkpoint(next_id)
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

        rows = self.dataset.load_training_rows(modality)
        distinct = sorted({r[0] for r in rows})
        if len(distinct) < 2 or len(rows) < 4:
            raise ValueError(
                f"当前「{modality}」模态有效样本不足（已收集 {len(distinct)} 类 / {len(rows)} 条），"
                "至少需要 2 类动作、合计 ≥ 4 条样本才可启动训练"
            )

        clean_name = (model_name or "").strip() or f"羽球动作分类器-{time.strftime('%m%d-%H%M')}"
        with self._lock:
            self._training_state = {
                "status": "running",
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
            args=(clean_name, modality, epochs, lr, hidden_dim, rows),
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
        rows: list[tuple[str, str, np.ndarray]],
    ):
        started = time.perf_counter()
        try:
            import torch
            import torch.nn as nn

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with self._lock:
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
                self._registry["models"].insert(0, meta)
                self._registry["activeId"] = model_id
                self._save_registry()
                self._load_active_checkpoint(model_id)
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
    ) -> dict[str, Any]:
        with self._lock:
            bundle = self._active_bundle
        if bundle is None:
            return {
                "mode": "no_model",
                "ready": False,
                "message": "尚未部署自定义羽球动作模型，请先在「01 数据采集」采集样本并在「02 模型训练」完成训练",
                "probabilities": [],
            }

        import torch

        started = time.perf_counter()
        vec = extract_sequence_features(pose_frames, imu_samples, modality=bundle["modality"])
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
