"""Download datasets that are directly available without an account.

This script does not log in, does not read tokens, and skips gated or
oversized collections. Interrupted files resume from a .partial sibling.

PowerShell:
    .\\.venv\\Scripts\\python.exe scripts\\download_datasets.py
    .\\.venv\\Scripts\\python.exe scripts\\download_datasets.py --only thinothw-train-00000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_ROOT = ROOT / "dataset" / "downloads"
INVENTORY_PATH = ROOT / "reports" / "dataset_inventory.json"

HF = "https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP/resolve/main"

# Sizes and sha256 values are the Git LFS object ids published by the dataset API.
THINOTHW_FILES = [
    {
        "id": "thinothw-test",
        "split": "test",
        "path": "data/test-00000-of-00001.parquet",
        "size": 425259131,
        "sha256": "8da4515213a85521ead96cda028478e9762ce8a4f6c4fd5cb365ff38bc987a08",
    },
    {
        "id": "thinothw-validation",
        "split": "validation",
        "path": "data/validation-00000-of-00001.parquet",
        "size": 435234415,
        "sha256": "fe0fc263e1f5e1adfdc1ee1dfc92fbafeb592504e3da742cf0702e4d1553c099",
    },
    {
        "id": "thinothw-train-00000",
        "split": "train",
        "path": "data/train-00000-of-00004.parquet",
        "size": 444519042,
        "sha256": "303bb92fc042baf8af1072511621c4bb3068956caab9739bdc8161851f02469a",
    },
    {
        "id": "thinothw-train-00001",
        "split": "train",
        "path": "data/train-00001-of-00004.parquet",
        "size": 518853736,
        "sha256": "cd1b323c937e55d67eeacfe27b1cea20ce95658b3d4ec7667f10910c59ee0c00",
    },
    {
        "id": "thinothw-train-00002",
        "split": "train",
        "path": "data/train-00002-of-00004.parquet",
        "size": 540401209,
        "sha256": "cfd586a0b9bf01a0135dbec053dd974c45213f50e0e4c41b354a13a81d61c8c7",
    },
    {
        "id": "thinothw-train-00003",
        "split": "train",
        "path": "data/train-00003-of-00004.parquet",
        "size": 504052229,
        "sha256": "5c5d92d6698aaf2ff7789e3052beed6be459484e6cb9097c0325ab17637c6ce5",
    },
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path, expected_size: int) -> str:
    """Resume until the file reaches expected_size. Connections often close early."""

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    if dest.exists() and dest.stat().st_size == expected_size:
        return "already-present"
    last_error = "no attempt"
    for attempt in range(1, 81):
        done = partial.stat().st_size if partial.exists() else 0
        if done > expected_size:
            partial.unlink()
            done = 0
        if done == expected_size:
            partial.replace(dest)
            return "downloaded"
        headers = {"User-Agent": "Mozilla/5.0"}
        if done:
            headers["Range"] = f"bytes={done}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=180)
        except urllib.error.HTTPError as error:
            last_error = f"HTTP {error.code}"
            if error.code == 416 and done == expected_size:
                partial.replace(dest)
                return "resumed-complete"
            time.sleep(min(15, attempt))
            continue
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            last_error = str(error)
            time.sleep(min(15, attempt))
            continue
        try:
            with response:
                status = getattr(response, "status", 200)
                if done and status != 206:
                    last_error = f"range ignored HTTP {status} at {done} bytes"
                    print(f"{dest.name}: {last_error}; partial kept", flush=True)
                    time.sleep(min(15, attempt))
                    continue
                if done and status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {done}-"):
                        last_error = f"unexpected Content-Range {content_range!r}"
                        print(f"{dest.name}: {last_error}; partial kept", flush=True)
                        time.sleep(min(15, attempt))
                        continue
                mode = "ab" if done else "wb"
                with partial.open(mode) as handle:
                    last_report = done
                    while done < expected_size:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        done += len(chunk)
                        if done - last_report >= 50 * 1024 * 1024 or done == expected_size:
                            print(f"{dest.name}: {done}/{expected_size} bytes", flush=True)
                            last_report = done
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            last_error = str(error)
        if partial.exists() and partial.stat().st_size == expected_size:
            partial.replace(dest)
            return "downloaded"
        print(
            f"{dest.name}: connection closed at {partial.stat().st_size if partial.exists() else 0} bytes, retry {attempt}",
            flush=True,
        )
        time.sleep(1)
    raise RuntimeError(f"{dest.name} stopped at incomplete size after retries ({last_error}).")


def download_thinothw(selected: set[str] | None, verify: bool) -> list[dict]:
    results = []
    for item in THINOTHW_FILES:
        if selected and item["id"] not in selected:
            continue
        dest = DOWNLOAD_ROOT / "thinothw" / Path(item["path"]).name
        url = f"{HF}/{item['path']}?download=true"
        print(f"START {item['id']} -> {dest}", flush=True)
        started = time.time()
        try:
            status = _download(url, dest, item["size"])
            digest = _sha256(dest) if verify else None
            if verify and digest != item["sha256"]:
                status = "checksum-mismatch"
            record = {
                "id": item["id"],
                "status": status,
                "bytes": dest.stat().st_size if dest.exists() else 0,
                "sha256": digest,
                "expected_sha256": item["sha256"],
                "path": str(dest),
                "seconds": round(time.time() - started, 1),
            }
        except Exception as error:
            record = {
                "id": item["id"],
                "status": "failed",
                "error": str(error),
                "path": str(dest),
            }
            print(f"FAILED {item['id']}: {error}", flush=True)
        else:
            print(f"DONE {item['id']} {record['status']}", flush=True)
        results.append(record)
    failed_ids = {item["id"] for item in results if item.get("status") in {"failed", "checksum-mismatch"}}
    if failed_ids:
        print(f"RETRY {sorted(failed_ids)}", flush=True)
        time.sleep(3)
        retried = []
        for item in THINOTHW_FILES:
            if item["id"] not in failed_ids:
                continue
            if selected and item["id"] not in selected:
                continue
            dest = DOWNLOAD_ROOT / "thinothw" / Path(item["path"]).name
            url = f"{HF}/{item['path']}?download=true"
            try:
                status = _download(url, dest, item["size"])
                digest = _sha256(dest) if verify else None
                record = {
                    "id": item["id"],
                    "status": "checksum-mismatch" if verify and digest != item["sha256"] else status,
                    "bytes": dest.stat().st_size if dest.exists() else 0,
                    "sha256": digest,
                    "path": str(dest),
                }
            except Exception as error:
                record = {"id": item["id"], "status": "failed", "error": str(error), "path": str(dest)}
            print(f"RETRY DONE {item['id']} {record['status']}", flush=True)
            retried.append(record)
        by_id = {item["id"]: item for item in results}
        for item in retried:
            by_id[item["id"]] = item
        results = list(by_id.values())
    return results


def inventory(downloaded: list[dict]) -> dict:
    free = None
    try:
        import shutil

        free = shutil.disk_usage(ROOT).free
    except OSError:
        free = None
    present = []
    root = DOWNLOAD_ROOT / "thinothw"
    if root.exists():
        for path in sorted(root.glob("*.parquet")):
            present.append({"path": str(path), "bytes": path.stat().st_size})
    return {
        "generated_by": "scripts/download_datasets.py",
        "disk_free_bytes": free,
        "downloaded_this_run": downloaded,
        "files_on_disk": present,
        "datasets": [
            {
                "id": "thinothw-identity-isolated",
                "url": "https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP",
                "access": "direct",
                "gated": False,
                "license": "CC-BY-4.0 for this curation. Upstream FaceForensics++, Celeb-DF, FFHQ, and DF40 terms still apply and are research-oriented.",
                "label_map": {"0": "FAKE", "1": "REAL"},
                "our_class_map": {"REAL": 0, "FAKE": 1},
                "approx_images": 142837,
                "approx_download_bytes": 2868319762,
                "videos": 0,
                "note": "Images are already 260x260 face crops. The parquet has no identity column. Keep the publisher train/validation/test split.",
            },
            {
                "id": "prithiv-deepfake-vs-real-60k",
                "url": "https://huggingface.co/datasets/prithivMLmods/Deepfake-vs-Real-60K",
                "access": "gated-auto",
                "gated": True,
                "license": "apache-2.0 on the card, but the Hub requires accepting access conditions.",
                "downloaded": False,
            },
            {
                "id": "vibecheck",
                "url": "https://huggingface.co/datasets/nask-deepfakes/VIBECHECK",
                "access": "gated",
                "gated": True,
                "downloaded": False,
            },
            {
                "id": "df26",
                "url": "https://huggingface.co/datasets/DF26/DF26",
                "access": "gated",
                "gated": True,
                "downloaded": False,
            },
            {
                "id": "unifaceforge-real",
                "url": "https://huggingface.co/datasets/TheDeepDas/UniFaceForge-Real-Images",
                "access": "gated-contact",
                "gated": True,
                "downloaded": False,
            },
            {
                "id": "scaledf",
                "url": "https://huggingface.co/datasets/scaledf/ScaleDF",
                "access": "direct-but-too-large",
                "gated": False,
                "downloaded": False,
                "note": "Multi-million-image collection. Not downloaded. It does not fit the free disk on this machine.",
            },
            {
                "id": "openforensics",
                "url": "https://zenodo.org/records/5528418",
                "access": "direct",
                "gated": False,
                "downloaded": False,
                "note": "Zenodo files are public. Whole images mix real and forged faces, so they are not a binary face-crop label set. Not downloaded in this run.",
            },
            {
                "id": "140k-real-and-fake-faces",
                "url": "https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces",
                "access": "kaggle-account",
                "gated": True,
                "downloaded": False,
            },
            {
                "id": "cifake",
                "url": "https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images",
                "access": "kaggle-account",
                "gated": True,
                "downloaded": False,
                "note": "General synthetic-versus-real images, not a facial deepfake set.",
            },
            {
                "id": "faceforensics++",
                "url": "https://github.com/ondyari/FaceForensics",
                "access": "request-form",
                "gated": True,
                "downloaded": False,
            },
            {
                "id": "celeb-df-v2",
                "url": "https://github.com/yuezunli/celeb-deepfakeforensics",
                "access": "author-request",
                "gated": True,
                "downloaded": False,
            },
            {
                "id": "dfdc",
                "url": "https://ai.meta.com/datasets/dfdc/",
                "access": "dataset-terms",
                "gated": True,
                "downloaded": False,
            },
            {
                "id": "wilddeepfake",
                "url": "https://github.com/OpenTAI/wild-deepfake",
                "access": "author-terms",
                "gated": True,
                "downloaded": False,
            },
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Download directly available deepfake datasets.")
    parser.add_argument("--only", action="append", default=[], help="File id to download. Repeatable.")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    selected = set(args.only) if args.only else None
    downloaded = download_thinothw(selected, verify=not args.no_verify)
    payload = inventory(downloaded)
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    INVENTORY_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {INVENTORY_PATH}", flush=True)
    if any(item.get("status") in {"failed", "checksum-mismatch"} for item in downloaded):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
