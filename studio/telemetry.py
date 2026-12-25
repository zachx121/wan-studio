"""Background GPU / VRAM / CPU telemetry sampler (30-minute rolling window)."""
import subprocess
import threading
import time
from collections import deque

try:
    import psutil
except ImportError:
    psutil = None


class TelemetryMonitor:
    def __init__(self, interval_sec: float = 3.0, max_points: int = 600):
        self.interval_sec = interval_sec
        self.history = deque(maxlen=max_points)
        self.gpu_name = "No NVIDIA GPU"
        self._lock = threading.Lock()
        self._thread = None
        self._stop = False

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop = False
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _query_nvidia(self):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=2,
                text=True,
            ).strip()
            if out:
                first = out.splitlines()[0]
                parts = [p.strip() for p in first.split(",")]
                if len(parts) >= 4:
                    self.gpu_name = parts[0]
                    return (
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                    )
        except Exception:
            pass
        return 0.0, 0.0, 0.0

    def _query_cpu(self):
        if psutil is not None:
            try:
                return float(psutil.cpu_percent(interval=None))
            except Exception:
                pass
        try:
            load1 = os.getloadavg()[0]
            cpus = os.cpu_count() or 1
            return min(100.0, round(load1 / cpus * 100.0, 1))
        except Exception:
            return 0.0

    def _sample_once(self):
        gpu_util, vram_used, vram_total = self._query_nvidia()
        cpu_util = self._query_cpu()
        point = {
            "ts": int(time.time()),
            "gpu": round(gpu_util, 1),
            "cpu": round(cpu_util, 1),
            "vram_used_mb": round(vram_used, 0),
            "vram_total_mb": round(vram_total, 0),
        }
        with self._lock:
            self.history.append(point)

    def _loop(self):
        while not self._stop:
            time.sleep(self.interval_sec)
            self._sample_once()

    def snapshot(self):
        with self._lock:
            pts = list(self.history)
        latest = pts[-1] if pts else {"ts": int(time.time()), "gpu": 0.0, "cpu": 0.0, "vram_used_mb": 0, "vram_total_mb": 0}
        gpu_peak = max((p["gpu"] for p in pts), default=0.0)
        cpu_peak = max((p["cpu"] for p in pts), default=0.0)
        return {
            "gpu_name": self.gpu_name,
            "latest": latest,
            "gpu_peak": gpu_peak,
            "cpu_peak": cpu_peak,
            "history": pts,
        }


import os  # noqa: E402

monitor = TelemetryMonitor()
