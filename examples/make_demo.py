# Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
# All rights reserved except as granted in LICENSE. See NOTICE.md.

"""Generate a small synthetic example for a software check only."""

import csv
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


def build(dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    t = from_origin(500000, 3900000, 10, 10)
    r, c = np.indices((384, 384))
    h = (
        1900
        + 160 * np.sin(c / 42)
        + 80 * np.cos(r / 35)
        + 0.14 * r
        + 32 * np.sin((r + c) / 18)
    )
    rng = np.random.default_rng(411)
    signal = np.exp(0.38 * np.gradient(h, axis=1) / 3.0)
    sar = np.stack(
        [base * signal * rng.gamma(6, 1 / 6, size=h.shape) for base in (0.09, 0.017)]
    )
    sar[:, :2, :5] = -9999
    for name, bands, labels in [
        ("sar.tif", sar, ["VV linear sigma0", "VH linear sigma0"]),
        ("reference.tif", h[None], ["Synthetic reference (m)"]),
    ]:
        with rasterio.open(
            dest / name,
            "w",
            driver="GTiff",
            width=h.shape[1],
            height=h.shape[0],
            count=len(labels),
            crs="EPSG:32639",
            transform=t,
            dtype="float32",
            nodata=-9999,
            compress="deflate",
        ) as f:
            f.write(bands.astype("float32"))
            f.descriptions = tuple(labels)
            f.update_tags(
                SOURCE="SYNTHETIC SOFTWARE TEST ONLY",
                CREATOR="Saeed Mohammadnejad Niazi and Mahdi Hasanlou",
                LICENSE="See LICENSE",
            )
    with (dest / "points.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x_m", "y_m", "z_m"])
        for i, j in rng.choice(
            np.arange(6, h.shape[0] - 5), size=(30, 2), replace=False
        ):
            x = t.c + t.a * (j + 0.5)
            y = t.f + t.e * (i + 0.5)
            writer.writerow([x, y, float(np.float32(h[i, j]))])


if __name__ == "__main__":
    build(Path(__file__).parent / "synthetic")
