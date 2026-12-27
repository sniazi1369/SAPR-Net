# Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
# All rights reserved except as granted in LICENSE. See NOTICE.md.

import argparse
import json
from pathlib import Path

import torch

from . import BANNER
from .geo import run


def main():
    print(BANNER, flush=True)
    p = argparse.ArgumentParser(
        description="Reconstruct elevations with pretrained SAPR-Net."
    )
    p.add_argument("--sar", required=True, type=Path, help="Two-band VV,VH GeoTIFF.")
    p.add_argument("--units", required=True, choices=["linear", "db", "standardized"])
    p.add_argument("--points", type=Path, required=True, help="CSV with x_m,y_m,z_m.")
    p.add_argument(
        "--reference",
        type=Path,
        help="Optional single-band elevation raster for scoring only.",
    )
    p.add_argument("--out", type=Path, required=True, help="New directory.")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument(
        "--mode",
        choices=["predict", "replay"],
        default="predict",
        help="Replay keeps the original weighted result and coverage, without anchor restoration.",
    )
    p.add_argument(
        "--precision",
        choices=["auto", "fp32", "bf16"],
        default="auto",
        help="Auto uses BF16 on supported CUDA devices.",
    )
    args = p.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable. Try --device cpu.")
    if args.out.exists():
        p.error("Output already exists. Choose a new directory.")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    report = run(**vars(args))
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "report.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
