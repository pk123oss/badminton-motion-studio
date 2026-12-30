"""Build a source and model bundle from an explicit allowlist. No user dataset."""
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md", "LICENSE", "requirements.txt", "requirements-gpu.txt", "requirements-pose-options.txt",
    "server.py", "access_policy.py", "action_pipeline.py", "sample_quality.py", "imu_units.py",
    "imu_bridge.py", "local_runtime.py", "pose_platform.py", "raw_capture.py", "shuttle_detection.py",
    "match_analyzer.py", "skeleton_video.py", "system_metrics.py", "start.ps1", "启动平台.cmd",
    "deploy/package.py", "deploy/Caddyfile", "deploy/公网部署.md",
    "web/index.html", "web/styles.css", "web/studio-app.js", "web/ble-client.js",
    "web/camera-manager.js", "web/raw-capture.js", "web/vendor/chart.umd.js", "web/vendor/lucide.min.js",
    "web/vendor/lucide-LICENSE.txt", "web/vendor/vue.global.prod.js",
    "ESP32/BLE_README.md", "ESP32/ble_receive.py", "ESP32/mpu6050_ble/mpu6050_ble.ino",
    "ESP32/mpu6050_usb/mpu6050_usb.ino",
    "tests/browser-capture.test.cjs", "tests/raw-capture.test.cjs", "tests/shuttle.test.cjs",
    "tests/test_action_pipeline.py", "tests/test_ble_and_api.py", "tests/test_imu_units.py",
    "tests/test_platform.py", "tests/test_raw_capture.py", "tests/test_remote_capture.py",
    "tests/test_shuttle_detection.py", "tests/test_match_analyzer.py", "tests/test_skeleton_video.py",
    "tests/test_package.py",
    "models/yolo11n-pose.pt", "Good-Badminton-main/weights/yolo11s-ball.pt",
    "Good-Badminton-main/videos/demo.mp4", "Good-Badminton-main/README.md", "Good-Badminton-main/LICENSE",
)
OPTIONAL_MODELS = (
    ".cache/torch/hub/checkpoints/rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.onnx",
    ".cache/torch/hub/checkpoints/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.onnx",
    ".cache/torch/hub/checkpoints/yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx",
)


def build():
    entries = list(REQUIRED)
    entries.extend(name for name in OPTIONAL_MODELS if (ROOT / name).is_file())
    for lib in ("I2Cdev", "MPU6050"):
        for path in sorted((ROOT / "ESP32/libraries" / lib).iterdir()):
            if path.is_file() and (path.suffix in (".h", ".cpp") or path.name in ("library.json", "keywords.txt")):
                entries.append(path.relative_to(ROOT).as_posix())
    target = ROOT / "dist" / "羽动工作站-公网部署.zip"
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        package = Path(tmp) / target.name
        with ZipFile(package, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for name in entries:
                path = ROOT / name
                if not path.is_file() or path.resolve() != path:
                    raise ValueError(f"文件缺失或指向其他位置，停止打包 {name}")
                archive.write(path, "MotionStudio/" + name)
        with ZipFile(package) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(entries):
                raise RuntimeError("压缩包校验失败")
        package.replace(target)
    print(f"{target} ({len(entries)} files, {target.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    build()
