"""Download RETECO v1.1 Track 2 at the pinned revision and record input hashes.

    python scripts/download_data.py [--data work/reteco_data] [--manifest results/data_manifest.json]

The data is not redistributed with this repository. Every input file's SHA-256 goes into the
manifest, so any later run can check that it read exactly these bytes.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "DataScience-UIBK/RETECO-SemEval2027"
REVISION = "c21e10ba8aa60eaa201f60fc4604364469c5ec17"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest(data: Path) -> dict:
    files = sorted(p for p in data.rglob("*") if p.is_file() and ".cache" not in p.parts)
    return {p.relative_to(data).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work/reteco_data")
    ap.add_argument("--manifest", default="results/data_manifest.json")
    ap.add_argument("--check-only", action="store_true", help="hash the existing files and compare to the manifest")
    a = ap.parse_args()
    data = (ROOT / a.data) if not Path(a.data).is_absolute() else Path(a.data)
    out = (ROOT / a.manifest) if not Path(a.manifest).is_absolute() else Path(a.manifest)
    if a.check_only:
        saved = json.loads(out.read_text(encoding="utf-8"))["files"]
        now = manifest(data)
        bad = sorted(k for k in saved if now.get(k, {}).get("sha256") != saved[k]["sha256"])
        print(json.dumps({"files_checked": len(saved), "mismatched_or_missing": bad}, indent=1))
        sys.exit(1 if bad else 0)
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=str(data),
                      allow_patterns=["track2_recor/*", "README.md", "split_manifest.json"])
    files = manifest(data)
    domains = sorted({k.split("/")[1] for k in files if k.startswith("track2_recor/")})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"repository": REPO, "revision": REVISION, "domains": domains,
                               "files": files}, indent=2), encoding="utf-8", newline="\n")
    print(f"{len(files)} files, {len(domains)} domains -> {out}")


if __name__ == "__main__":
    main()
