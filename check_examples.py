# Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
# All rights reserved except as granted in LICENSE. See NOTICE.md.

"""Recompute the two study windows, then compare their cores to archived predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from saprnet import BANNER, __copyright__, __license__, __version__
from saprnet.geo import run

DATA = Path(__file__).resolve().parent / "examples"
CORE = Window(128, 128, 256, 256)


def compare(folder, archive):
    with rasterio.open(folder / "dem.tif") as pred, rasterio.open(archive) as expected:
        t = pred.window_transform(CORE)
        if (
            pred.shape != (512, 512)
            or expected.shape != (256, 256)
            or expected.crs != pred.crs
            or not t.almost_equals(expected.transform, precision=1e-6)
        ):
            raise ValueError("Archived and reconstructed grids differ.")
        a = pred.read(1, window=CORE, masked=True)
        b = expected.read(1, masked=True)
        if (
            a.count() != 65536
            or b.count() != 65536
            or not np.isfinite(a.data).all()
            or not np.isfinite(b.data).all()
        ):
            raise ValueError(
                "The study examples require 65,536 finite, paired core values."
            )
        diff = a.data.astype("float64") - b.data.astype("float64")
        for name, val, title in [
            ("core.tif", a.data, "Reconstructed elevation (m)"),
            ("difference.tif", diff, "Reconstruction minus archived prediction (m)"),
        ]:
            with rasterio.open(
                folder / name,
                "w",
                driver="GTiff",
                height=256,
                width=256,
                transform=t,
                crs=pred.crs,
                count=1,
                nodata=-9999,
                dtype="float32",
                compress="deflate",
                predictor=3,
            ) as out:
                out.write(val.astype("float32"), 1)
                out.set_band_description(1, title)
                out.update_tags(
                    SOFTWARE=f"SAPR-Net {__version__}",
                    MODEL_CREDIT=__copyright__,
                    MODEL_TERMS=__license__,
                    SOURCE_CREDITS="Contains modified Copernicus Sentinel data (2025-2026). NASA/NGA SRTM. See NOTICE.md",
                )
        return {
            "cells": diff.size,
            "rmse_difference_m": float(np.sqrt(np.mean(diff**2))),
            "mae_difference_m": float(abs(diff).mean()),
            "mean_difference_m": float(diff.mean()),
            "p95_absolute_difference_m": float(np.percentile(abs(diff), 95)),
            "max_absolute_difference_m": float(abs(diff).max()),
            "pearson_r": float(np.corrcoef(a.data.ravel(), b.data.ravel())[0, 1]),
            "identical_cells": int((diff == 0).sum()),
        }


def main():
    print(BANNER, flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--precision", choices=["fp32", "bf16", "auto"], default="fp32")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--region", choices=["R042", "R050", "both"], default="both")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if args.out.exists() or args.batch < 1:
        parser.error("Choose a new directory and a positive batch size.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    results = []
    for rid in ("R042", "R050") if args.region == "both" else (args.region,):
        folder = args.out / rid
        src = DATA / rid
        print("Reconstructing", rid, flush=True)
        report = run(
            src / "sar.tif",
            src / "points.csv",
            folder,
            "standardized",
            device=args.device,
            batch=args.batch,
            mode="replay",
            precision=args.precision,
        )
        if report["points"] != 1000:
            raise ValueError("Expected 1,000 regional observations.")
        # Open the stored output only after inference is complete.
        comparison = compare(folder, src / "expected_core.tif")
        report["source_credit"] = (
            "Contains modified Copernicus Sentinel data (2025-2026). NASA/NGA SRTM."
        )
        report["archived_prediction_comparison"] = comparison
        (folder / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        results.append(
            dict(
                region=rid,
                device=report["device"],
                precision=report["precision"],
                batch=args.batch,
                **comparison,
            )
        )
        print(
            f"{rid} RMS difference from archive = {comparison['rmse_difference_m']:.6f} m"
        )
    with (args.out / "comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(
        "Comparison with archived model outputs only. This does not measure terrain accuracy."
    )


if __name__ == "__main__":
    main()
