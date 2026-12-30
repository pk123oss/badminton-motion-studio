import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import time
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from access_policy import AccessPolicy, public_origin
from action_pipeline import ActionModelManager, DatasetStore
from imu_bridge import imu_bridge
from match_analyzer import MatchAnalyzer, save_temp_video
from pose_platform import PoseEngine, VALID_IMGSZ
from raw_capture import CaptureInfo, CaptureEnd, RawCapture, MAX_SECONDS
from shuttle_detection import DEFAULT_CONFIDENCE, ShuttleDetector, find_weights
from skeleton_video import SkeletonVideoManager
from system_metrics import read_system_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("badminton.server")

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
PUBLIC_ORIGIN = public_origin(os.getenv("MOTION_PUBLIC_ORIGIN", ""))
PUBLIC_PASSWORD = os.getenv("MOTION_PUBLIC_PASSWORD", "") if PUBLIC_ORIGIN else ""
if PUBLIC_ORIGIN and not PUBLIC_PASSWORD and __name__ == "__main__":
    from getpass import getpass
    PUBLIC_PASSWORD = getpass("为公网工作站设置登录密码（用户名 studio，输入不回显）: ")
if PUBLIC_ORIGIN and not PUBLIC_PASSWORD.strip():
    raise RuntimeError("公网模式需要登录密码，已停止启动")
DATA_DIR = Path(os.getenv("MOTION_DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR = Path(os.getenv("MOTION_MODEL_DIR", ROOT / "models"))
MODEL_DIR.mkdir(exist_ok=True)

engine = PoseEngine(MODEL_DIR, os.getenv("MOTION_MODEL_PATH"))
BADMINTON_DIR = ROOT / "Good-Badminton-main"
SHUTTLE_DEMO = BADMINTON_DIR / "videos" / "demo.mp4"
shuttle_detector = ShuttleDetector(
    find_weights(MODEL_DIR, BADMINTON_DIR, os.getenv("MOTION_BALL_MODEL_PATH"))
)
dataset_store = DatasetStore(DATA_DIR / "dataset", capture_dir=DATA_DIR / "采集", pose_reader=engine.read_training_video)
action_models = ActionModelManager(MODEL_DIR / "actions", dataset_store)
match_analyzer = MatchAnalyzer(ROOT, MODEL_DIR, engine, shuttle_detector, os.getenv("MOTION_MATCH_ANALYZER_WEIGHTS"))
skeleton_videos = SkeletonVideoManager(dataset_store, engine)

# Accessed on the single ASGI event loop. A capture reserves the inference
# engines across tabs, including work that outlives a cancelled HTTP request.
capture_active = False
model_jobs = set()


async def model_call(func, *args):
    if capture_active:
        raise RuntimeError("正在采集原始数据，已暂停模型计算")
    job = asyncio.create_task(asyncio.to_thread(func, *args))
    model_jobs.add(job)
    job.add_done_callback(model_jobs.discard)
    return await asyncio.shield(job)


def release_models():
    import gc
    import sys

    engine.release_accelerator()
    with shuttle_detector.lock:
        shuttle_detector.model = None
    torch = sys.modules.get("torch")
    if torch and torch.cuda.is_initialized():
        # This only applies after an earlier analysis or training run. A
        # capture-only session must never initialize CUDA to clean it up.
        torch.cuda.synchronize()
        gc.collect()
        clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_workspaces:
            clear_workspaces()
        torch.cuda.empty_cache()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not PUBLIC_ORIGIN:
        imu_bridge.start()
    try:
        yield
    finally:
        if not PUBLIC_ORIGIN:
            imu_bridge.stop()


app = FastAPI(title="羽毛球动作分析平台", version="1.0.0", lifespan=lifespan)
app.add_middleware(AccessPolicy, public_url=PUBLIC_ORIGIN, password=PUBLIC_PASSWORD)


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


class ReviewRequest(BaseModel):
    decision: Literal["auto", "include", "exclude"]
    modality: Literal["pose", "imu", "fusion"] | None = None


class SkeletonizeRequest(BaseModel):
    sample_id: str | None = None


class ActionPredictRequest(BaseModel):
    modality: Literal["pose", "imu", "fusion"] | None = None
    pose: list[dict] = Field(default_factory=list)
    imu: list[dict] = Field(default_factory=list)


# ---------- Health & System Metrics ----------

@app.get("/api/health")
def health():
    dataset = dataset_store.summary()
    return {
        "ok": True,
        "version": "1.0.0",
        "model": engine.status(),
        "shuttle": {**shuttle_detector.status(), "demoAvailable": SHUTTLE_DEMO.is_file()},
        "matchAnalyzer": match_analyzer.status(),
        "ble": {"mode": "web_bluetooth"} if PUBLIC_ORIGIN else imu_bridge.bridge_status(),
        "dataset": {
            "total": dataset["total"],
            "distinctClasses": dataset["distinctClasses"],
        },
        "actionModel": action_models.list_models().get("activeModel"),
        "capabilities": {
            "rawCapture": True,
            "wsPose": True,
            "wsImu": not PUBLIC_ORIGIN,
            "browserCapture": True,
            "independentCapture": True,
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
        return await model_call(engine.select, request.backend)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/pose/infer-frame")
async def infer_frame(request: InferRequest):
    if request.imgsz not in VALID_IMGSZ:
        raise HTTPException(400, f"imgsz must be one of {VALID_IMGSZ}")
    try:
        return await model_call(engine.infer_base64, request.image, request.confidence, request.imgsz)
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
        return await model_call(engine.infer_bytes, raw_bytes, confidence, imgsz)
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
                result = await model_call(engine.infer_bytes, raw_bytes, confidence, imgsz)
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


# ---------- Shuttlecock tracking (independent of the selected pose backend) ----------

@app.get("/api/shuttle/demo")
def shuttle_demo():
    if not SHUTTLE_DEMO.is_file():
        raise HTTPException(404, "未找到本机比赛示例")
    return FileResponse(SHUTTLE_DEMO, media_type="video/mp4")


@app.post("/api/shuttle/infer-binary")
async def infer_shuttle(
    request: Request,
    confidence: float = Query(default=DEFAULT_CONFIDENCE, ge=0.01, le=1),
    imgsz: int = Query(default=640),
):
    if imgsz not in VALID_IMGSZ:
        raise HTTPException(400, f"imgsz must be one of {VALID_IMGSZ}")
    raw = await request.body()
    try:
        def detect():
            frame = PoseEngine.decode_bytes_to_bgr(raw)
            return shuttle_detector.detect(frame, confidence, imgsz)

        return await model_call(detect)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/offline/match-analyze")
async def start_offline_match_analyze(
    demo: bool = Query(default=False),
    file: UploadFile | None = File(default=None),
):
    if capture_active:
        raise HTTPException(409, "正在采集原始数据，已暂停模型计算")
    if demo:
        if not SHUTTLE_DEMO.is_file():
            raise HTTPException(404, "未找到本机比赛示例")
        try:
            return await asyncio.to_thread(match_analyzer.start, SHUTTLE_DEMO, "羽毛球比赛示例")
        except RuntimeError as exc:
            raise HTTPException(409 if "正在运行" in str(exc) else 503, str(exc)) from exc
    if file is None:
        raise HTTPException(400, "请先选择需要分析的离线视频文件")
    raw = await file.read()
    if len(raw) > 300 * 1024 * 1024:
        raise HTTPException(413, "视频文件过大（上限 300 MB）")
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    try:
        tmp_path = await asyncio.to_thread(save_temp_video, raw, suffix)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        return await asyncio.to_thread(
            match_analyzer.start,
            tmp_path,
            file.filename or "离线视频",
            cleanup_path=tmp_path,
        )
    except RuntimeError as exc:
        raise HTTPException(409 if "正在运行" in str(exc) else 503, str(exc)) from exc


@app.get("/api/offline/match-analyze/status")
def get_offline_match_analyze_status():
    return match_analyzer.job_status()


# ---------- Dataset, Training & Badminton Action Inference ----------

@app.websocket("/ws/capture")
async def ws_capture(websocket: WebSocket):
    global capture_active
    await websocket.accept()
    capture = None
    reserved = False
    try:
        info = CaptureInfo.model_validate_json(await asyncio.wait_for(websocket.receive_text(), 8))
        if PUBLIC_ORIGIN and info.modality != "imu" and info.transport != "vp8":
            raise ValueError("远程采集需要压缩传输，请刷新页面")
        if capture_active:
            raise ValueError("另一窗口正在采集，请稍后再试")
        capture_active = reserved = True
        if model_jobs:
            await asyncio.gather(*tuple(model_jobs), return_exceptions=True)
        if action_models.training_status()["status"] == "running":
            raise ValueError("训练正在进行，请在训练结束后采集")
        if match_analyzer.job_status()["status"] == "running":
            raise ValueError("离线视频动作分析正在进行，请在结束后采集")
        if skeleton_videos.status()["status"] == "running":
            raise ValueError("骨架视频转换正在进行，请在结束后采集")
        await asyncio.to_thread(release_models)
        capture = await asyncio.to_thread(RawCapture, dataset_store.capture_dir, info)
        await websocket.send_json({"type": "ready", "maxSeconds": MAX_SECONDS})
        deadline = time.monotonic() + MAX_SECONDS + (90 if info.transport == "vp8" else 15)
        while True:
            # An IMU-only session transmits a single batch when the user stops.
            remaining = deadline - time.monotonic()
            message = await asyncio.wait_for(websocket.receive(), remaining if info.modality == "imu" else min(30, remaining))
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                await asyncio.to_thread(capture.push, message["bytes"], time.time() * 1000)
                continue
            end = CaptureEnd.model_validate_json(message["text"])
            meta = await asyncio.to_thread(capture.finish, end, dataset_store)
            await websocket.send_json({"type": "saved", "sample": meta, "summary": dataset_store.summary()})
            break
    except WebSocketDisconnect:
        return
    except Exception as exc:
        if isinstance(exc, ValidationError):
            detail = "采集信息无效，请检查采集模式和所选设备的数据"
        elif isinstance(exc, TimeoutError):
            detail = "等待采集数据超时，未保存"
        elif isinstance(exc, ImportError):
            detail = "缺少视频编码组件，请安装 requirements.txt 中的 av"
        elif isinstance(exc, (ValueError, RuntimeError)):
            detail = str(exc)
        else:
            logger.exception("Raw capture failed")
            detail = "写入 MP4 或 CSV 失败，请检查磁盘空间和编码组件"
        await websocket.send_json({"type": "error", "detail": detail})
    finally:
        if reserved:
            capture_active = False
        if capture:
            await asyncio.to_thread(capture.close)
    await websocket.close()


@app.get("/api/dataset/samples")
def list_dataset_samples():
    return dataset_store.summary()


@app.post("/api/dataset/samples/skeletonize")
async def start_skeletonize(request: SkeletonizeRequest | None = None):
    if capture_active:
        raise HTTPException(409, "正在采集原始数据，已暂停模型计算")
    req = request or SkeletonizeRequest()
    try:
        return await asyncio.to_thread(skeleton_videos.start, req.sample_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/dataset/samples/skeletonize/status")
def get_skeletonize_status():
    return skeleton_videos.status()


@app.put("/api/dataset/samples/{sample_id}/review")
def review_sample(sample_id: str, request: ReviewRequest):
    try:
        dataset_store.set_review(sample_id, request.decision, request.modality)
    except KeyError as exc:
        raise HTTPException(404, "样本不存在") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return dataset_store.summary()


@app.get("/api/dataset/samples/{sample_id}/files/{filename}")
def sample_file(sample_id: str, filename: str):
    path = dataset_store.capture_file(sample_id, filename)
    if not path:
        raise HTTPException(404, "原始文件不存在")
    return FileResponse(path, headers={"Cache-Control": "private, no-store"},
                        filename=path.parent.name + path.suffix,
                        content_disposition_type="inline" if filename == "video.mp4" else "attachment")


@app.post("/api/dataset/samples")
async def create_dataset_sample(request: DatasetSampleRequest):
    try:
        meta = await model_call(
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
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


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
        return await model_call(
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
    try:
        return await model_call(action_models.predict, request.pose, request.imu, request.modality)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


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
    "raw-capture.js",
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

    cert = os.getenv("MOTION_TLS_CERT") or None
    key = os.getenv("MOTION_TLS_KEY") or None
    if (cert or key) and not (cert and key and PUBLIC_ORIGIN):
        raise SystemExit("直接 HTTPS 需要同时提供 MOTION_PUBLIC_ORIGIN、MOTION_TLS_CERT 和 MOTION_TLS_KEY")
    if cert:
        host, port = os.getenv("MOTION_HOST", "0.0.0.0"), urlsplit(PUBLIC_ORIGIN).port or 443
    else:
        host, port = "127.0.0.1", int(os.getenv("MOTION_PORT", "8000"))
    uvicorn.run(
        app,
        host=host, port=port, ssl_certfile=cert, ssl_keyfile=key,
        proxy_headers=bool(PUBLIC_ORIGIN and not cert),
        forwarded_allow_ips="127.0.0.1",
        ws_per_message_deflate=False,
        ws_max_queue=3,
    )
