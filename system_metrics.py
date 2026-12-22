import shutil
import subprocess
import time

import psutil


_last_gpu = {"at": 0.0, "value": None}


def _gpu_stats():
    now = time.monotonic()
    if now - _last_gpu["at"] < 0.8:
        return _last_gpu["value"]
    executable = shutil.which("nvidia-smi")
    if not executable:
        value = None
    else:
        try:
            output = subprocess.check_output(
                [executable, "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=1.5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip().splitlines()[0]
            util, used, total, temperature = [float(part.strip()) for part in output.split(",")]
            value = {
                "utilizationPercent": util,
                "memoryUsedMiB": used,
                "memoryTotalMiB": total,
                "temperatureC": temperature,
            }
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            value = None
    _last_gpu.update(at=now, value=value)
    return value


def read_system_metrics():
    memory = psutil.virtual_memory()
    return {
        "timestamp": time.time(),
        "cpuPercent": psutil.cpu_percent(interval=None),
        "memoryPercent": memory.percent,
        "memoryUsedMiB": round(memory.used / (1024 * 1024)),
        "memoryTotalMiB": round(memory.total / (1024 * 1024)),
        "gpu": _gpu_stats(),
    }