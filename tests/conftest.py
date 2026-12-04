import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAMPLE = Path(os.environ.get("RETECO_SAMPLE", ROOT / "work" / "RETECO" / "docs" / "sample_data"))


@pytest.fixture(scope="session")
def mini_release(tmp_path_factory):
    """Tiny release built from the organisers' sample package (numbers on it mean nothing)."""
    if not (SAMPLE / "track2_recor" / "benchmark.jsonl").exists():
        pytest.skip(f"organisers' sample data not found at {SAMPLE}; "
                    "git clone https://github.com/DataScienceUIBK/RETECO.git work/RETECO")
    out = tmp_path_factory.mktemp("mini")
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_mini_release.py"), "--sample", str(SAMPLE),
                    "--out", str(out), "--n-distract", "200"], check=True, capture_output=True)
    return out
