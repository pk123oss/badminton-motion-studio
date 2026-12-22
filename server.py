import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from action_pipeline import ActionModelManager, DatasetStore
from imu_bridge import imu_bridge
from pose_platform import PoseEngine, VALID_IMGSZ
from system_metrics import read_system_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("badminton.server")

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
DATA_DIR = Path(os.getenv("MOTION_DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR = Path(os.getenv("MOTION_MODEL_DIR", ROOT / "models"))
MODEL_DIR.mkdir(exist_ok=True)

engine = PoseEngine(MODEL_DIR, os.getenv("MOTION_MODEL_PATH"))
dataset_store = DatasetStore(DATA_DIR / "dataset")
action_models = ActionModelManager(MODEL_DIR / "actions", dataset_store)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    imu_bridge.start()
    yield
    imu_bridge.stop()


app = FastAPI(title="羽毛球动作分析平台", version="1.0.0", lifespan=lifespan)


class ImuConnectRequest(BaseModel):
    device_id: str | None = None
    address: str | None = None
    auto_reconnect: bool = True


class ImuScanRequest(BaseModel):
    timeout: float = Field(default=5.0, ge=1.5, le=12.0)
    include_all: bool = False


class ImuCalibrateRequest(BaseModel):
    reset: bool = False


class InferRequest(BaseModel):
    image: str = Field(min_length=8)
    confidence: float = Field(default=0.25, ge=0, le=1)
    imgsz: int = Field(default=640)


class BackendRequest(BaseModel):
    backend: str


class DatasetSampleRequest(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    label_name: str = Field(default="", max_length=40)
    duration_sec: float = Field(default=1.0, ge=0.1, le=120.0)
    note: str = Field(default="", max_length=120)
    pose: list[dict] = Field(default_factory=list)
    imu: list[dict] = Field(default_factory=list)


class TrainStartRequest(BaseModel):
    model_name: str = Field(default="", max_length=60)
    modality: str = Field(default="fusion")
    epochs: int = Field(default=60, ge=10, le=300)
    lr: float = Field(default=0.003, ge=0.0001, le=0.1)
    hidden_dim: int = Field(default=128, ge=32, le=256)


class ActionPredictRequest(BaseModel):
    pose: list[dict] = Field(default_factory=list)
    imu: list[dict] = Field(default_factory=list)


# ---------- Health & System Metrics ----------

@app.get("/api/health")
def health():
    return {
        "ok": True,
        "version": "1.0.0",
        "model": engine.status(),
        "ble": imu_bridge.bridge_status(),
        "dataset": {
            "total": dataset_store.summary()["total"],
            "distinctClasses": dataset_store.summary()["distinctClasses"],
        },
        "actionModel": action_models.list_models().get("activeModel"),
        "capabilities": {
            "wsPose": True,
            "wsImu": True,
            "binaryInfer": True,
            "actionPipeline": True,
            "validImgsz": list(VALID_IMGSZ),
        },
    }


@app.get("/api/system/metrics")
def system_metrics():
    return read_system_metrics()


# ---------- IMU / BLE REST & WebSocket ----------

@app.get("/api/imu/devices")
def imu_devices(after: int | None = None):
    return imu_bridge.list_devices(after)


@app.post("/api/imu/scan")
async def imu_scan(request: ImuScanRequest | None = None):
    req = request or ImuScanRequest()
    try:
        return await asyncio.to_thread(imu_bridge.scan, req.timeout, req.include_all)
    except RuntimeError as exc:
        msg = str(exc)
        status_code = 409 if "已暂停扫描" in msg else 503
        raise HTTPException(status_code, msg) from exc


@app.post("/api/imu/connect")
async def imu_connect(request: ImuConnectRequest):
    try:
        return await asyncio.to_thread(
            imu_bridge.connect,
            request.device_id,
            request.address,
            request.auto_reconnect,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/imu/disconnect")
async def imu_disconnect():
    return await asyncio.to_thread(imu_bridge.disconnect)


@app.post("/api/imu/calibrate")
async def imu_calibrate(request: ImuCalibrateRequest | None = None):
    req = request or ImuCalibrateRequest()
    try:
        return await asyncio.to_thread(imu_bridge.calibrate, req.reset)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/imu/reset-stats")
async def imu_reset_stats():
    return await asyncio.to_thread(imu_bridge.reset_stats)


@app.websocket("/ws/imu")
async def ws_imu(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    queue = imu_bridge.subscribe(loop)
    try:
        # Send immediate snapshot upon connect
        await websocket.send_json({"type": "snapshot", "ts": time.time(), **imu_bridge.list_devices()})

        sample_buffer = []
        last_meta = None
        last_flush = time.monotonic()

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=0.04)
                if event["type"] == "sample":
                    sample_buffer.append(event["sample"])
                    last_meta = event["meta"]
                else:
                    # Flush any pending samples first, then push state change immediately
                    if sample_buffer:
                        await websocket.send_json({"type": "samples", "samples": sample_buffer, "meta": last_meta})
                        sample_buffer = []
                        last_flush = time.monotonic()
                    await websocket.send_json(event)
            except asyncio.TimeoutError:
                pass

            now = time.monotonic()
            if sample_buffer and (now - last_flush >= 0.035 or len(sample_buffer) >= 8):
                await websocket.send_json({"type": "samples", "samples": sample_buffer, "meta": last_meta})
                sample_buffer = []
                last_flush = now
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        imu_bridge.unsubscribe(loop, queue)


# ---------- Pose Inference REST & Binary WebSocket ----------

@app.get("/api/pose/status")
def pose_status():
    return engine.status()


@app.put("/api/pose/backend")
async def select_pose_backend(request: BackendRequest):
    try:
        return await asyncio.to_thread(engine.select, request.backend)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/pose/infer-frame")
async def infer_frame(request: InferRequest):
    if request.imgsz not in VALID_IMGSZ:
        raise HTTPException(400, f"imgsz must be one of {VALID_IMGSZ}")
    try:
        return await asyncio.to_thread(engine.infer_base64, request.image, request.confidence, request.imgsz)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/pose/infer-binary")
async def infer_binary(
    request: Request,
    confidence: float = Query(default=0.25, ge=0.0, le=1.0),
    imgsz: int = Query(default=640),
):
    if imgsz not in VALID_IMGSZ:
        raise HTTPException(400, f"imgsz must be one of {VALID_IMGSZ}")
    raw_bytes = await request.body()
    if not raw_bytes:
        raise HTTPException(400, "empty image payload")
    try:
        return await asyncio.to_thread(engine.infer_bytes, raw_bytes, confidence, imgsz)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.websocket("/ws/pose")
async def ws_pose(websocket: WebSocket):
    await websocket.accept()
    confidence = 0.25
    imgsz = 640
    seq = 0
    try:
        await websocket.send_json({"type": "ready", "model": engine.status()})
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            text_payload = message.get("text")
            if text_payload is not None:
                try:
                    cmd = json.loads(text_payload)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "detail": "invalid json message"})
                    continue
                if cmd.get("type") == "config":
                    new_conf = cmd.get("confidence", confidence)
                    new_imgsz = cmd.get("imgsz", imgsz)
                    if isinstance(new_conf, (int, float)) and 0 <= new_conf <= 1:
                        confidence = float(new_conf)
                    if isinstance(new_imgsz, int) and new_imgsz in VALID_IMGSZ:
                        imgsz = new_imgsz
                    await websocket.send_json({"type": "configured", "confidence": confidence, "imgsz": imgsz})
                elif cmd.get("type") == "ping":
                    await websocket.send_json({"type": "pong", "ts": time.time()})
                continue

            raw_bytes = message.get("bytes")
            if not raw_bytes:
                continue

            seq += 1
            started = time.perf_counter()
            try:
                result = await asyncio.to_thread(engine.infer_bytes, raw_bytes, confidence, imgsz)
                server_ms = round((time.perf_counter() - started) * 1000, 1)
                await websocket.send_json({
                    "type": "pose",
                    "seq": seq,
                    "serverMs": server_ms,
                    "transport": "ws",
                    **result,
                })
            except ValueError as exc:
                await websocket.send_json({"type": "error", "seq": seq, "code": 400, "detail": str(exc)})
            except RuntimeError as exc:
                await websocket.send_json({"type": "error", "seq": seq, "code": 503, "detail": str(exc)})
    except WebSocketDisconnect:
        pass


# ---------- Dataset, Training & Badminton Action Inference ----------

@app.get("/api/dataset/samples")
def list_dataset_samples():
    return dataset_store.summary()


@app.post("/api/dataset/samples")
async def create_dataset_sample(request: DatasetSampleRequest):
    try:
        meta = await asyncio.to_thread(
            dataset_store.add_sample,
            request.label,
            request.label_name,
            request.pose,
            request.imu,
            request.duration_sec,
            request.note,
        )
        return {"sample": meta, "summary": dataset_store.summary()}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/dataset/samples/{sample_id}")
async def delete_dataset_sample(sample_id: str):
    deleted = await asyncio.to_thread(dataset_store.delete_sample, sample_id)
    if not deleted:
        raise HTTPException(404, "未找到指定的数据样本")
    return dataset_store.summary()


@app.get("/api/dataset/export")
async def export_dataset():
    payload = await asyncio.to_thread(dataset_store.export_all)
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": 'attachment; filename="badminton-dataset.json"'},
    )


@app.post("/api/training/start")
async def start_training(request: TrainStartRequest):
    try:
        return await asyncio.to_thread(
            action_models.start_training,
            request.model_name,
            request.modality,
            request.epochs,
            request.lr,
            request.hidden_dim,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/training/status")
def get_training_status():
    return action_models.training_status()


@app.get("/api/models/actions")
def list_action_models():
    return action_models.list_models()


@app.post("/api/models/actions/{model_id}/activate")
async def activate_action_model(model_id: str):
    try:
        return await asyncio.to_thread(action_models.activate_model, model_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.delete("/api/models/actions/{model_id}")
async def delete_action_model(model_id: str):
    try:
        return await asyncio.to_thread(action_models.delete_model, model_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/action/predict")
async def predict_action(request: ActionPredictRequest):
    return await asyncio.to_thread(action_models.predict, request.pose, request.imu)


# ---------- Static Frontend ----------

@app.get("/")
def index():
    return FileResponse(
        WEB_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


PUBLIC_ASSETS = frozenset((
    "styles.css",
    "ble-client.js",
    "camera-manager.js",
    "studio-app.js",
    "vendor/vue.global.prod.js",
    "vendor/chart.umd.js",
    "vendor/lucide.min.js",
))


@app.get("/static/{asset:path}", include_in_schema=False)
def public_asset(asset: str):
    if asset not in PUBLIC_ASSETS:
        raise HTTPException(404)
    headers = (
        {"Cache-Control": "public, max-age=86400"}
        if asset.startswith("vendor/")
        else {"Cache-Control": "no-store, no-cache, must-revalidate"}
    )
    return FileResponse(WEB_DIR / asset, headers=headers)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("MOTION_HOST", "127.0.0.1"),
        port=int(os.getenv("MOTION_PORT", "8000")),
    )
