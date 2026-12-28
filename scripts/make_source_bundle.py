"""Zip the current project so Colab can use this working tree, not an old clone.

The archive excludes virtualenvs, downloaded datasets, caches, and uploads.
It includes the baseline weights so Colab can score the original CNN.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "project_source_bundle.zip"
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "dataset",
    "uploads",
    "archive",
    ".ipynb_checkpoints",
}
SKIP_SUFFIXES = {".pyc", ".partial"}


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        OUTPUT.unlink()
    count = 0
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT)
            if any(part in SKIP_DIRS for part in relative.parts):
                continue
            if path.suffix in SKIP_SUFFIXES:
                continue
            if relative.as_posix() == "reports/project_source_bundle.zip":
                continue
            archive.write(path, relative.as_posix())
            count += 1
    print(f"Wrote {OUTPUT} with {count} files and {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
