"""Commercial-grade project-local BLE IMU bridge used by the FastAPI application.

Design highlights:
- Zero radio contention on Windows WinRT BLE: never runs passive scanning while
  connecting, streaming notifications, or reconnecting.
- Dynamic BLE discovery by IMU service UUID and name prefix, with optional
  all-device diagnostic discovery and RSSI signal quality reporting.
- Explicit connection state machine with instant disconnect detection via
  Bleak's disconnected_callback and bounded exponential-backoff auto-reconnect.
- Real-time telemetry metrics: actual sampling rate (Hz), packet loss rate (%),
  swing peaks (|a| g, |w| deg/s), and runtime software gyro tare calibration.
- Pub/sub event fan-out for low-latency WebSocket streaming (/ws/imu) while
  remaining 100% compatible with legacy HTTP polling (/api/imu/devices).
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import logging
import re
import struct
import threading
import time
from typing import Any

from bleak import BleakClient, BleakScanner
from imu_units import SCALES, sample_features

logger = logging.getLogger("badminton.imu")

SERVICE_UUID = "e3180c11-41ae-4c18-8ec5-522e6c753ef7"
DATA_UUID = "e3180c12-41ae-4c18-8ec5-522e6c753ef7"
PACKET = struct.Struct("<BBHI6h")

DEVICES = {"01": "一号设备"}
DEVICE_NAMES = {"01": {"Badminton-IMU", "Badminton-IMU-01"}}
KNOWN_UNIT_LABELS = {
    "01": "一号设备",
    "02": "二号设备",
    "03": "三号设备",
    "04": "四号设备",
}
NAME_PREFIXES = ("badminton-imu", "yudong-imu", "racket-imu")
MAX_RECONNECT_ATTEMPTS = 8
TARGET_SAMPLE_HZ = 50.0


def signal_quality_from_rssi(rssi: int | None) -> str:
    if rssi is None:
        return "unknown"
    if rssi >= -60:
        return "excellent"
    if rssi >= -72:
        return "good"
    if rssi >= -84:
        return "fair"
    return "weak"


def classify_ble_error(exc: Exception | str) -> tuple[str, str]:
    text = str(exc) or exc.__class__.__name__
    lower = text.lower()
    if any(k in lower for k in ("turned on", "powered off", "bluetooth is not", "radio", "adapter", "winrt")):
        return "BLUETOOTH_OFF", "本机蓝牙适配器未开启或不可用，请在系统设置中打开蓝牙后重试"
    if any(k in lower for k in ("not found", "could not find", "no device")):
        return "DEVICE_NOT_FOUND", "未发现目标传感器广播，请确认设备已上电且未连接其他主机"
    if isinstance(exc, TimeoutError) or "timeout" in lower:
        return "CONNECT_TIMEOUT", "蓝牙连接超时，请靠近设备或重启传感器后重试"
    if any(k in lower for k in ("unreachable", "access denied", "refused", "failed to connect")):
        return "CONNECT_FAILED", "设备连接被拒绝或信号过弱，请靠近主机并重试"
    if any(k in lower for k in ("characteristic", "service", "gatt")):
        return "GATT_ERROR", "未找到兼容的 IMU 数据服务特征，请确认固件协议版本 (v1/v2)"
    return "BLE_ERROR", text


@dataclass
class DeviceState:
    id: str
    name: str
    local_name: str = ""
    address: str = ""
    rssi: int | None = None
    service_matched: bool = True
    status: str = "offline"
    last_seen: float = 0.0
    connected_at: float = 0.0
    packets: int = 0
    gaps: int = 0
    last_sequence: int | None = None
    reconnect_attempts: int = 0
    auto_reconnect: bool = True
    gyro_offset: tuple[float, float, float] | None = None
    peak_accel_g: float = 0.0
    peak_gyro_dps: float = 0.0
    sample: dict[str, Any] = field(default_factory=dict)
    history: deque = field(default_factory=lambda: deque(maxlen=1000))
    arrival_times: deque = field(default_factory=lambda: deque(maxlen=150))
    raw_gyro_window: deque = field(default_factory=lambda: deque(maxlen=60))
    error: str = ""
    error_code: str = ""
    ble_device: Any = field(default=None, repr=False)

    def sample_rate_hz(self, now: float | None = None) -> float:
        if self.status != "connected" or len(self.arrival_times) < 2:
            return 0.0
        now_ts = now if now is not None else time.time()
        if now_ts - self.arrival_times[-1] > 1.5:
            return 0.0
        cutoff = now_ts - 2.0
        recent = [ts for ts in self.arrival_times if ts >= cutoff]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        if span <= 0.05:
            return 0.0
        return round((len(recent) - 1) / span, 1)

    def loss_rate_percent(self) -> float:
        total = self.packets + self.gaps
        if total <= 0:
            return 0.0
        return round((self.gaps / total) * 100.0, 2)

    def public(self) -> dict[str, Any]:
        now = time.time()
        return {
            "id": self.id,
            "name": self.name,
            "localName": self.local_name or self.name,
            "address": self.address,
            "rssi": self.rssi,
            "signalQuality": signal_quality_from_rssi(self.rssi),
            "serviceMatched": self.service_matched,
            "status": self.status,
            "lastSeen": self.last_seen,
            "connectedAt": self.connected_at,
            "packets": self.packets,
            "gaps": self.gaps,
            "lossRate": self.loss_rate_percent(),
            "sampleRateHz": self.sample_rate_hz(now),
            "targetRateHz": 100 if self.sample.get("protocol") == 2 else TARGET_SAMPLE_HZ,
            "reconnectAttempts": self.reconnect_attempts,
            "maxReconnectAttempts": MAX_RECONNECT_ATTEMPTS,
            "autoReconnect": self.auto_reconnect,
            "calibrated": self.gyro_offset is not None,
            "gyroOffset": list(self.gyro_offset) if self.gyro_offset else None,
            "peakAccelG": round(self.peak_accel_g, 2),
            "peakGyroDps": round(self.peak_gyro_dps, 1),
            "sample": self.sample,
            "error": self.error,
            "errorCode": self.error_code,
        }


class ImuBridge:
    def __init__(self):
        self._lock = threading.RLock()
        self._devices: dict[str, DeviceState] = {
            key: DeviceState(key, name, local_name=f"Badminton-IMU-{key}")
            for key, name in DEVICES.items()
        }
        self._selected: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._connect_task: asyncio.Task | None = None
        self._scan_lock: asyncio.Lock | None = None
        self._scanning: bool = False
        self._last_scan_at: float = 0.0
        self._adapter_error: str = ""
        self._adapter_error_code: str = ""
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._ready.clear()
            self._thread = threading.Thread(target=self._run, name="imu-ble", daemon=True)
            self._thread.start()
        self._ready.wait(timeout=3.0)

    def stop(self):
        loop = self._loop
        if loop and not loop.is_closed():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._shutdown_async(), loop)
                fut.result(timeout=4.0)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._stop = asyncio.Event()
        self._scan_lock = asyncio.Lock()
        self._ready.set()
        try:
            self._loop.run_until_complete(self._main_loop())
        finally:
            pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self._loop.close()

    async def _main_loop(self):
        # Single startup discovery scan so nearby sensors appear without continuous radio contention.
        asyncio.create_task(self._initial_scan())
        await self._stop.wait()

    async def _initial_scan(self):
        try:
            await asyncio.sleep(0.4)
            if self._stop and not self._stop.is_set() and self._selected is None:
                await self._perform_scan(timeout=3.5, include_all=False)
        except Exception as exc:
            logger.debug("Initial BLE scan skipped/failed: %s", exc)

    async def _shutdown_async(self):
        self._selected = None
        if self._connect_task and not self._connect_task.done():
            self._connect_task.cancel()
            try:
                await asyncio.wait_for(self._connect_task, timeout=2.5)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        if self._stop:
            self._stop.set()

    # ---------- Pub/Sub for WebSocket streaming ----------

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=120)
        with self._lock:
            self._subscribers.add((loop, queue))
        return queue

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue):
        with self._lock:
            self._subscribers.discard((loop, queue))

    def _emit_event(self, event_type: str, payload: dict[str, Any]):
        message = {"type": event_type, "ts": time.time(), **payload}
        with self._lock:
            targets = list(self._subscribers)
        for sub_loop, queue in targets:
            if sub_loop.is_closed():
                continue

            def _push(q=queue, msg=message):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

            try:
                sub_loop.call_soon_threadsafe(_push)
            except RuntimeError:
                pass

    def _broadcast_state(self, event_type: str = "state"):
        self._emit_event(event_type, self.list_devices())

    # ---------- Device matching & registry ----------

    @staticmethod
    def _device_id_for_name(label: str) -> str | None:
        if not label:
            return None
        for device_id, names in DEVICE_NAMES.items():
            if label in names or label.endswith(f"-{device_id}"):
                return device_id
        match = re.search(r"-(\d{2})$", label.strip())
        if match and label.lower().startswith(NAME_PREFIXES):
            return match.group(1)
        return None

    @staticmethod
    def _is_imu_advertisement(label: str, service_uuids: list[str] | tuple[str, ...] | None) -> bool:
        uuids = {str(u).lower() for u in (service_uuids or ())}
        if SERVICE_UUID.lower() in uuids:
            return True
        lower = (label or "").strip().lower()
        return any(lower.startswith(prefix) for prefix in NAME_PREFIXES)

    @staticmethod
    def _slug_from_address(address: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9]", "", address or "").lower()
        return f"ble-{cleaned[-6:]}" if cleaned else f"ble-{int(time.time())}"

    def _upsert_discovered_device(
        self,
        device: Any,
        local_name: str,
        rssi: int | None,
        service_matched: bool,
    ) -> DeviceState:
        now = time.time()
        address = getattr(device, "address", "") or ""
        unit_id = self._device_id_for_name(local_name)

        with self._lock:
            existing: DeviceState | None = None
            if unit_id and unit_id in self._devices:
                existing = self._devices[unit_id]
            elif address:
                for state in self._devices.values():
                    if state.address and state.address.lower() == address.lower():
                        existing = state
                        break

            if existing is None:
                device_id = unit_id or self._slug_from_address(address)
                friendly = KNOWN_UNIT_LABELS.get(unit_id, local_name or f"IMU ({address[-5:]})") if unit_id else (local_name or f"BLE ({address})")
                existing = DeviceState(
                    id=device_id,
                    name=friendly,
                    local_name=local_name or friendly,
                    address=address,
                    service_matched=service_matched,
                )
                self._devices[device_id] = existing

            existing.address = address or existing.address
            if local_name:
                existing.local_name = local_name
            existing.rssi = rssi if rssi is not None else existing.rssi
            existing.service_matched = existing.service_matched or service_matched
            existing.last_seen = now
            existing.ble_device = device
            if existing.status in ("offline", "error"):
                existing.status = "available"
                existing.error = ""
                existing.error_code = ""
            return existing

    # ---------- Scanning (conflict-free) ----------

    def _has_active_link(self) -> bool:
        with self._lock:
            if not self._selected or self._selected not in self._devices:
                return False
            return self._devices[self._selected].status in ("connecting", "connected", "reconnecting")

    def scan(self, timeout: float = 5.0, include_all: bool = False) -> dict[str, Any]:
        timeout = max(1.5, min(float(timeout), 12.0))
        if self._has_active_link():
            raise RuntimeError("当前已连接或正在连接传感器，为避免 Windows 蓝牙信道干扰已暂停扫描；请先断开后再扫描")
        self.start()
        if self._loop is None:
            raise RuntimeError("BLE 服务正在启动，请稍后重试")
        future = asyncio.run_coroutine_threadsafe(
            self._perform_scan(timeout=timeout, include_all=include_all),
            self._loop,
        )
        try:
            future.result(timeout=timeout + 8.0)
        except Exception as exc:
            code, msg = classify_ble_error(exc)
            with self._lock:
                self._adapter_error = msg
                self._adapter_error_code = code
            raise RuntimeError(msg) from exc
        return self.list_devices()

    async def _perform_scan(self, timeout: float = 5.0, include_all: bool = False):
        if self._scan_lock is None:
            return
        async with self._scan_lock:
            if self._has_active_link():
                return
            with self._lock:
                self._scanning = True
                self._adapter_error = ""
                self._adapter_error_code = ""
            self._broadcast_state("scan_started")
            try:
                found = await BleakScanner.discover(timeout=timeout, return_adv=True)
                now = time.time()
                seen_ids: set[str] = set()
                for device, advertisement in found.values():
                    local_name = (getattr(advertisement, "local_name", None) or getattr(device, "name", None) or "").strip()
                    service_uuids = getattr(advertisement, "service_uuids", None) or []
                    rssi = getattr(advertisement, "rssi", None)
                    matched = self._is_imu_advertisement(local_name, service_uuids)
                    if not matched and not (include_all and local_name):
                        continue
                    state = self._upsert_discovered_device(device, local_name, rssi, matched)
                    seen_ids.add(state.id)

                with self._lock:
                    self._last_scan_at = now
                    # Mark stale non-connected devices as offline if unseen for > 45s
                    for dev_id, state in self._devices.items():
                        if dev_id not in seen_ids and state.status == "available" and (now - state.last_seen) > 45.0:
                            state.status = "offline"
            except Exception as exc:
                code, msg = classify_ble_error(exc)
                with self._lock:
                    self._adapter_error = msg
                    self._adapter_error_code = code
                logger.warning("BLE scan failed (%s): %s", code, exc)
                raise
            finally:
                with self._lock:
                    self._scanning = False
                self._broadcast_state("scan_finished")

    # ---------- Status & Listing ----------

    def bridge_status(self) -> dict[str, Any]:
        with self._lock:
            selected_state = self._devices.get(self._selected) if self._selected else None
            return {
                "running": bool(self._thread and self._thread.is_alive()),
                "scanning": self._scanning,
                "lastScanAt": self._last_scan_at,
                "selected": self._selected,
                "connected": bool(selected_state and selected_state.status == "connected"),
                "deviceCount": len(self._devices),
                "adapterError": self._adapter_error,
                "adapterErrorCode": self._adapter_error_code,
            }

    def list_devices(self, after: int | None = None) -> dict[str, Any]:
        with self._lock:
            ordered = sorted(
                self._devices.values(),
                key=lambda s: (
                    0 if s.id == self._selected else 1,
                    0 if s.status == "connected" else 1,
                    0 if s.service_matched else 1,
                    -(s.rssi if s.rssi is not None else -999),
                    s.id,
                ),
            )
            result: dict[str, Any] = {
                "selected": self._selected,
                "scanning": self._scanning,
                "lastScanAt": self._last_scan_at,
                "adapterError": self._adapter_error,
                "adapterErrorCode": self._adapter_error_code,
                "devices": [state.public() for state in ordered],
            }
            if after is not None and self._selected and self._selected in self._devices:
                result["samples"] = [
                    s for s in self._devices[self._selected].history if s["cursor"] > after
                ]
            return result

    # ---------- Connect / Disconnect / Calibration ----------

    def connect(
        self,
        device_id: str | None = None,
        address: str | None = None,
        auto_reconnect: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            target_id = device_id
            if not target_id and address:
                for state in self._devices.values():
                    if state.address.lower() == address.lower():
                        target_id = state.id
                        break
                if not target_id:
                    target_id = self._slug_from_address(address)
                    self._devices[target_id] = DeviceState(
                        id=target_id,
                        name=f"BLE ({address})",
                        address=address,
                        service_matched=False,
                    )
            if not target_id or target_id not in self._devices:
                raise ValueError("未知的 IMU 设备，请先扫描附近蓝牙设备")
            self._devices[target_id].auto_reconnect = bool(auto_reconnect)

        self.start()
        if self._loop is None:
            raise RuntimeError("BLE 服务正在启动，请稍后重试")
        future = asyncio.run_coroutine_threadsafe(self._connect(target_id), self._loop)
        try:
            future.result(timeout=15)
        except Exception as exc:
            _, msg = classify_ble_error(exc)
            raise RuntimeError(msg or "BLE 连接失败") from exc
        return self.list_devices()

    async def _connect(self, device_id: str):
        if self._connect_task and not self._connect_task.done():
            self._connect_task.cancel()
            try:
                await asyncio.wait_for(self._connect_task, timeout=3.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        with self._lock:
            self._selected = device_id
            state = self._devices[device_id]
            state.status = "connecting"
            state.error = ""
            state.error_code = ""
            state.reconnect_attempts = 0
        self._broadcast_state("connecting")
        self._connect_task = asyncio.create_task(self._maintain_connection(device_id))
        await asyncio.sleep(0)

    async def _resolve_ble_target(self, state: DeviceState):
        # 1. Fast path: use cached BLEDevice if seen recently (avoids 8s rescan delay)
        if state.ble_device is not None and (time.time() - state.last_seen) < 60.0:
            return state.ble_device
        # 2. Address lookup if known
        if state.address:
            dev = await BleakScanner.find_device_by_address(state.address, timeout=6.0)
            if dev is not None:
                return dev
        # 3. Filter lookup by unit name or service UUID
        device_id = state.id
        return await BleakScanner.find_device_by_filter(
            lambda d, a: (
                self._device_id_for_name((a.local_name or d.name or "").strip()) == device_id
                or (
                    device_id == "01"
                    and SERVICE_UUID.lower() in {str(u).lower() for u in (a.service_uuids or ())}
                )
            ),
            timeout=7.0,
        )

    def _handle_packet(self, state: DeviceState, data: bytes):
        if len(data) != PACKET.size:
            with self._lock:
                state.error = f"无效数据包长度: {len(data)} (预期 {PACKET.size})"
                state.error_code = "INVALID_PACKET"
            return

        version, flags, seq, timestamp, *axes = PACKET.unpack(data)
        if version not in SCALES or flags != 0:
            with self._lock:
                state.error = f"不支持的数据协议 v{version}/flags={flags}"
                state.error_code = "UNSUPPORTED_PROTOCOL"
            return

        now = time.time()
        with self._lock:
            if state.sample.get("protocol", version) != version:
                state.gyro_offset = None
                state.raw_gyro_window.clear()
            gap = state.last_sequence is not None and seq != (state.last_sequence + 1) % 65536
            if state.last_sequence is not None:
                state.gaps += (seq - state.last_sequence - 1) & 0xFFFF
            state.last_sequence = seq
            state.packets += 1
            state.last_seen = now
            state.arrival_times.append(now)
            state.raw_gyro_window.append(tuple(axes[3:] + axes[:3]))
            features = sample_features(axes, gyro_offset=state.gyro_offset, protocol=version)
            state.peak_accel_g = max(state.peak_accel_g, features["accel_magnitude_g"])
            state.peak_gyro_dps = max(state.peak_gyro_dps, features["gyro_magnitude_dps"])
            state.sample = {"sequence": seq, "timestamp": timestamp, **features}
            record = {
                **state.sample,
                "raw": axes,
                "deviceId": state.id,
                "cursor": state.packets,
                "time": now * 1000.0,
                "gap": gap,
            }
            state.history.append(record)
            packet_meta = {
                "deviceId": state.id,
                "packets": state.packets,
                "gaps": state.gaps,
                "lossRate": state.loss_rate_percent(),
                "sampleRateHz": state.sample_rate_hz(now),
                "peakAccelG": round(state.peak_accel_g, 2),
                "peakGyroDps": round(state.peak_gyro_dps, 1),
            }

        self._emit_event("sample", {"sample": record, "meta": packet_meta})

    async def _maintain_connection(self, device_id: str):
        state = self._devices[device_id]
        attempt = 0

        while not self._stop.is_set() and self._selected == device_id:
            try:
                with self._lock:
                    state.status = "reconnecting" if attempt > 0 else "connecting"
                    state.reconnect_attempts = attempt
                self._broadcast_state("connecting" if attempt == 0 else "reconnecting")

                target = await self._resolve_ble_target(state)
                if target is None:
                    raise TimeoutError("未发现目标蓝牙传感器广播")

                with self._lock:
                    state.address = getattr(target, "address", state.address) or state.address
                    state.ble_device = target

                disconnected_event = asyncio.Event()

                def _on_disconnect(_client):
                    if self._loop and not self._loop.is_closed():
                        self._loop.call_soon_threadsafe(disconnected_event.set)

                async with BleakClient(
                    target,
                    timeout=10.0,
                    disconnected_callback=_on_disconnect,
                ) as client:
                    attempt = 0
                    with self._lock:
                        state.last_sequence = None
                        state.arrival_times.clear()
                        state.raw_gyro_window.clear()
                        state.status = "connected"
                        state.connected_at = time.time()
                        state.reconnect_attempts = 0
                        state.error = ""
                        state.error_code = ""
                    self._broadcast_state("connected")

                    def on_data(_sender, data):
                        self._handle_packet(state, bytes(data))

                    await client.start_notify(DATA_UUID, on_data)
                    try:
                        while client.is_connected and self._selected == device_id and not self._stop.is_set():
                            try:
                                await asyncio.wait_for(disconnected_event.wait(), timeout=0.5)
                                break
                            except asyncio.TimeoutError:
                                continue
                    finally:
                        if client.is_connected:
                            try:
                                await client.stop_notify(DATA_UUID)
                            except Exception:
                                pass

                # If user intentionally disconnected, exit cleanly without reconnecting
                if self._selected != device_id or self._stop.is_set():
                    break

                # Unexpected disconnect
                with self._lock:
                    auto_reconnect = state.auto_reconnect
                    state.ble_device = None
                if not auto_reconnect:
                    with self._lock:
                        state.status = "available"
                        state.error = "传感器连接已断开"
                        state.error_code = "DISCONNECTED"
                    self._broadcast_state("disconnected")
                    break

                attempt += 1
                if attempt > MAX_RECONNECT_ATTEMPTS:
                    with self._lock:
                        state.status = "error"
                        state.error = f"自动重连失败（已尝试 {MAX_RECONNECT_ATTEMPTS} 次），请检查设备电量后手动重连"
                        state.error_code = "RECONNECT_EXHAUSTED"
                    self._broadcast_state("error")
                    break

                backoff = min(1.5 * (2 ** (attempt - 1)), 15.0)
                with self._lock:
                    state.status = "reconnecting"
                    state.reconnect_attempts = attempt
                    state.error = f"连接意外中断，{backoff:.1f} 秒后进行第 {attempt}/{MAX_RECONNECT_ATTEMPTS} 次自动重连"
                    state.error_code = "RECONNECTING"
                self._broadcast_state("reconnecting")
                await asyncio.sleep(backoff)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                code, msg = classify_ble_error(exc)
                with self._lock:
                    state.ble_device = None
                    auto_reconnect = state.auto_reconnect
                if self._selected != device_id or self._stop.is_set():
                    break

                attempt += 1
                if not auto_reconnect or attempt > MAX_RECONNECT_ATTEMPTS or code == "BLUETOOTH_OFF":
                    with self._lock:
                        state.status = "error"
                        state.error = msg
                        state.error_code = code
                    self._broadcast_state("error")
                    break

                backoff = min(1.5 * (2 ** (attempt - 1)), 12.0)
                with self._lock:
                    state.status = "reconnecting"
                    state.reconnect_attempts = attempt
                    state.error = f"{msg}（{backoff:.1f}s 后重试 {attempt}/{MAX_RECONNECT_ATTEMPTS}）"
                    state.error_code = code
                self._broadcast_state("reconnecting")
                await asyncio.sleep(backoff)

        with self._lock:
            if state.status in ("connected", "connecting", "reconnecting"):
                state.status = "available" if state.last_seen and (time.time() - state.last_seen) < 120 else "offline"
            if self._selected != device_id:
                state.reconnect_attempts = 0
        self._broadcast_state("disconnected")

    def disconnect(self) -> dict[str, Any]:
        with self._lock:
            prev_id = self._selected
            self._selected = None
            if prev_id and prev_id in self._devices:
                state = self._devices[prev_id]
                state.reconnect_attempts = 0
                if state.status in ("connected", "connecting", "reconnecting", "error"):
                    state.status = "available" if state.last_seen and (time.time() - state.last_seen) < 120 else "offline"
                    state.error = ""
                    state.error_code = ""

        if self._loop and not self._loop.is_closed() and self._connect_task and not self._connect_task.done():
            async def _cancel_and_wait():
                task = self._connect_task
                if task and not task.done():
                    task.cancel()
                    try:
                        await asyncio.wait_for(task, timeout=3.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError):
                        pass

            try:
                asyncio.run_coroutine_threadsafe(_cancel_and_wait(), self._loop).result(timeout=4.0)
            except Exception:
                pass

        self._broadcast_state("disconnected")
        return self.list_devices()

    def calibrate(self, reset: bool = False) -> dict[str, Any]:
        with self._lock:
            if not self._selected or self._selected not in self._devices:
                raise ValueError("请先连接 IMU 传感器再执行静止归零校准")
            state = self._devices[self._selected]
            if reset:
                state.gyro_offset = None
                self._broadcast_state("calibrated")
                return self.list_devices()
            if (state.status != "connected" or len(state.raw_gyro_window) < 10
                    or time.time() - state.last_seen > 0.5):
                raise RuntimeError("有效采样数据不足，请保持球拍静止约 1 秒后重试")
            version = state.sample.get("protocol", 1)
            accel, gyro = SCALES[version]
            samples = list(state.raw_gyro_window)[-60 if version == 2 else -30:]
            limits = (gyro * 5,) * 3 + (accel * 0.15,) * 3
            if any(max(axis) - min(axis) > limit for axis, limit in zip(zip(*samples), limits)):
                raise RuntimeError("检测到球拍移动，放稳 1 秒后再归零")
            count = len(samples)
            ox = sum(s[0] for s in samples) / count
            oy = sum(s[1] for s in samples) / count
            oz = sum(s[2] for s in samples) / count
            state.gyro_offset = (round(ox, 2), round(oy, 2), round(oz, 2))
            state.peak_gyro_dps = 0.0
        self._broadcast_state("calibrated")
        return self.list_devices()

    def reset_stats(self) -> dict[str, Any]:
        with self._lock:
            if self._selected and self._selected in self._devices:
                state = self._devices[self._selected]
                state.packets = 0
                state.gaps = 0
                state.last_sequence = None
                state.peak_accel_g = 0.0
                state.peak_gyro_dps = 0.0
                state.history.clear()
                state.arrival_times.clear()
        self._broadcast_state("stats_reset")
        return self.list_devices()


imu_bridge = ImuBridge()
