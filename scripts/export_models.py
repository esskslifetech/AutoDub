#!/usr/bin/env python3
"""Export ONNX & CTranslate2 quantized model descriptors."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from autodub.models.onnx_export import export_model_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Export quantized ONNX/CTranslate2 model descriptors.")
    parser.add_argument("--out", default=str(REPO_ROOT / "demo_output" / "exported_models"), help="Output directory")
    parser.add_argument("--precision", default="int8", choices=["int8", "fp16", "fp32"])
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model ids (default: every registered model).",
    )
    args = parser.parse_args()

    selected = [m.strip() for m in args.models.split(",")] if args.models else None
    summary = export_model_manifest(args.out, models=selected, precision=args.precision)
    print(f"Exported {summary['count']} model descriptors ({summary['precision']}) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
