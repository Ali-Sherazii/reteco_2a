"""Cost bookkeeping: peak resident memory of this process and a hardware description."""
from __future__ import annotations

import os
import platform


def peak_rss_gb() -> float:
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 ** 3 if platform.system() == "Darwin" else r / 1024 ** 2
    except ImportError:
        pass
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1024 ** 3
    except ImportError:
        return float("nan")


def hardware() -> dict:
    out = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
           "logical_cpus": os.cpu_count(), "processor": platform.processor()}
    try:
        import psutil
        out["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except ImportError:
        pass
    return out
