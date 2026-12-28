"""Build a manifest and a dataset quality report from a local dataset.

This script does not download FaceForensics++, Celeb-DF, DFDC, or any other
gated dataset. Point --input at files you already have permission to use.

PowerShell:
    python prepare_dataset.py --input dataset\\raw --output dataset\\manifest.csv --report reports\\dataset_quality.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.dataset import DATASET_ACCESS, prepare


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a deepfake detection manifest.")
    parser.add_argument("--input", type=Path, help="Root folder of labeled media.")
    parser.add_argument("--output", type=Path, default=Path("dataset/manifest.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/dataset_quality.json"))
    parser.add_argument("--layout", choices=["generic", "ff++"], default="generic")
    parser.add_argument("--metadata", type=Path, default=None, help="Optional CSV of identity and source ids.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--external-dataset", action="append", default=[], help="Dataset name reserved for external testing.")
    parser.add_argument("--include-synthetic", action="store_true", help="Keep full-image synthetic sets in the face task.")
    parser.add_argument("--show-access", action="store_true", help="Print dataset access notes and exit.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.show_access:
        print(json.dumps(DATASET_ACCESS, indent=2))
        return 0
    if args.input is None:
        print("Pass --input, or use --show-access to print dataset license notes.", file=sys.stderr)
        return 2
    if not args.input.exists():
        print(f"Input folder does not exist: {args.input}", file=sys.stderr)
        print("No dataset was downloaded. See --show-access for license gates.", file=sys.stderr)
        return 2
    report = prepare(
        args.input,
        args.output,
        args.report,
        layout=args.layout,
        seed=args.seed,
        external_datasets=set(args.external_dataset),
        include_synthetic=args.include_synthetic,
        metadata_csv=args.metadata,
    )
    print(json.dumps({key: report[key] for key in report if key != "dataset_access"}, indent=2, default=str))
    if report.get("samples", 0) == 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
