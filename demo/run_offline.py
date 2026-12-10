"""Run the demo with the network cut off, to show it needs no external service.

    python demo/run_offline.py            # same as demo/app.py, plus the guard below

Every socket connection or DNS lookup that is not for this machine (127.0.0.1, ::1, localhost)
is refused and logged. Every few seconds the guard writes demo/fallback/offline_check.json with
the attempts it blocked and whether torch (the only GPU-capable library in the project) was ever
imported. The app itself is demo/app.py, unchanged.
"""
import json
import os
import platform
import runpy
import socket
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE / "fallback" / "offline_check.json"
LOCAL = {"127.0.0.1", "::1", "localhost", "0.0.0.0", ""}
BLOCKED = []


def _host(address):
    return str(address[0]) if isinstance(address, tuple) else str(address)


def _guard(fn):
    def wrapped(self, address, *a, **k):
        if self.family in (socket.AF_INET, socket.AF_INET6) and _host(address) not in LOCAL:
            BLOCKED.append(f"connect {address}")
            raise OSError(f"network blocked by demo/run_offline.py: {address}")
        return fn(self, address, *a, **k)
    return wrapped


socket.socket.connect = _guard(socket.socket.connect)
socket.socket.connect_ex = _guard(socket.socket.connect_ex)
_getaddrinfo = socket.getaddrinfo


def _gai(host, *a, **k):
    if host is not None and str(host) not in LOCAL:
        BLOCKED.append(f"dns {host}")
        raise socket.gaierror(f"network blocked by demo/run_offline.py: {host}")
    return _getaddrinfo(host, *a, **k)


socket.getaddrinfo = _gai
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"


def _report():
    while True:
        REPORT.parent.mkdir(exist_ok=True)
        REPORT.write_text(json.dumps({
            "blocked_attempts": BLOCKED, "torch_imported": "torch" in sys.modules,
            "checkpoint": "checkpoints/S7_drift_pr/seed42.json", "python": platform.python_version(),
            "virtual_env": sys.prefix != sys.base_prefix,
            "packages": {m: getattr(sys.modules[m], "__version__", "?") for m in ("gradio", "numpy", "scipy")
                         if m in sys.modules},
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        time.sleep(3)


threading.Thread(target=_report, daemon=True).start()
sys.argv = [str(HERE / "app.py")]
runpy.run_path(str(HERE / "app.py"), run_name="__main__")
