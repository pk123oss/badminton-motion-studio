import json
import os
from pathlib import Path
import socket
import sys
import time
import urllib.request
import webbrowser


ROOT = Path(__file__).resolve().parent
for name, relative in {
    "YOLO_CONFIG_DIR": ".config/ultralytics",
    "MPLCONFIGDIR": ".cache/matplotlib",
    "TORCH_HOME": ".cache/torch",
    "PIP_CACHE_DIR": ".cache/pip",
}.items():
    directory = ROOT / relative
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(directory)

# MediaPipe 0.10.x passes package resource paths through native code that can
# mis-handle this project's non-ASCII Windows path. Relative paths keep the
# resource lookup in the same project while avoiding that native conversion.
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
if os.name == "nt":
    try:
        import mediapipe.python.solution_base as solution_base

        resource_util = solution_base.resource_util
        original_set_resource_dir = resource_util.set_resource_dir
        resource_util.set_resource_dir = lambda path: original_set_resource_dir(os.path.relpath(path, ROOT))

        graph_config_type = solution_base.validated_graph_config.ValidatedGraphConfig
        original_initialize = graph_config_type.initialize

        def initialize_with_relative_resource(self, **kwargs):
            if "binary_graph_path" in kwargs:
                kwargs["binary_graph_path"] = os.path.relpath(kwargs["binary_graph_path"], ROOT)
            return original_initialize(self, **kwargs)

        graph_config_type.initialize = initialize_with_relative_resource
    except (ImportError, AttributeError):
        pass


def _port_open(port: int, timeout: float = 0.25) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _platform_alive(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as resp:
            if resp.status == 200:
                health = json.loads(resp.read())
                # A pre-upgrade process may still serve the new HTML from disk
                # but cannot handle the new detection requests.
                capabilities = health.get("capabilities", {})
                return bool(health.get("ok") and capabilities.get("rawCapture")
                            and capabilities.get("browserCapture") and capabilities.get("independentCapture"))
    except Exception:
        return False
    return False


def check_port_cli(preferred: int) -> str:
    for candidate in range(preferred, preferred + 21):
        if not _port_open(candidate):
            return f"FREE:{candidate}" if candidate == preferred else f"SHIFT:{candidate}"
        if _platform_alive(candidate):
            return f"ALIVE:{candidate}"
    return "FULL:0"


def open_when_ready_cli(url: str, timeout_sec: float = 35.0) -> None:
    deadline = time.time() + timeout_sec
    health_url = url.rstrip("/") + "/api/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.4)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--check-port":
        print(check_port_cli(int(sys.argv[2])))
    elif len(sys.argv) >= 3 and sys.argv[1] == "--open-when-ready":
        open_when_ready_cli(sys.argv[2])
