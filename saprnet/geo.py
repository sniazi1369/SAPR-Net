# Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
# All rights reserved except as granted in LICENSE. See NOTICE.md.

"""Prepare registered inputs, calculate IDW and blend overlapping predictions."""

import csv
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from scipy.spatial import cKDTree

from . import __copyright__, __license__, __version__
from .network import STATS, load_model

SIZE, STRIDE = 256, 128
NODATA = -9999.0


def starts(n):
    if n < SIZE:
        raise ValueError("Each raster dimension must be at least 256 pixels.")
    return sorted(set(range(0, n - SIZE + 1, STRIDE)) | {n - SIZE})


def grid(ds):
    t = ds.transform
    if (
        not ds.crs
        or not ds.crs.is_projected
        or abs(ds.crs.linear_units_factor[1] - 1) > 1e-8
    ):
        raise ValueError("Use a projected CRS with metre units.")
    if not np.allclose([t.a, t.b, t.d, t.e], [10, 0, 0, -10], rtol=0, atol=1.0e-6):
        raise ValueError("Use a north-up 10 m grid with no rotation.")
    starts(ds.width)
    starts(ds.height)
    return ds.height, ds.width


def check_match(a, b):
    if (
        a.shape != b.shape
        or a.crs != b.crs
        or not a.transform.almost_equals(b.transform, precision=1e-6)
    ):
        raise ValueError(
            "Reference must match the input CRS, dimensions and transform."
        )


def read_points(path, ds, allow_external_only=False):
    with open(path, encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        fields = reader.fieldnames or []
        z = next((x for x in ("z_m", "srtm_elevation_m") if x in fields), None)
        if z is None or not {"x_m", "y_m"} <= set(fields):
            raise ValueError("CSV needs x_m,y_m,z_m in the raster CRS.")
        xyz = np.asarray(
            [[float(r[key]) for key in ("x_m", "y_m", z)] for r in reader],
            dtype=np.float64,
        )
    if len(xyz) < 8 or not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= -9000):
        raise ValueError("Supply at least eight finite points with valid elevations.")
    t = ds.transform
    ij = np.column_stack(((xyz[:, 1] - t.f) / t.e - 0.5, (xyz[:, 0] - t.c) / t.a - 0.5))
    if np.max(np.abs(ij - np.rint(ij))) > 0.00005:
        raise ValueError(
            "Points must be 10 m pixel centres, including any external neighbours."
        )
    rc = np.rint(ij).astype("int64")
    if len(np.unique(rc, axis=0)) != len(rc):
        raise ValueError("Duplicate point locations.")
    inside = (rc >= 0).all(1) & (rc < ds.shape).all(1)
    if not allow_external_only and not inside.any():
        raise ValueError("No points in the raster. Check projected x,y and CRS.")
    # The source protocol creates points at exact grid centres. Rounding in
    # CSV can break ties between equally distant IDW neighbours. Only after
    # validating alignment to 0.0005 m, restore the original centre coordinates.
    xyz[:, 0] = t.c + t.a * (rc[:, 1] + 0.5)
    xyz[:, 1] = t.f + t.e * (rc[:, 0] + 0.5)
    return xyz, rc, inside


def surfaces(t, shape, xyz):
    tree = cKDTree(xyz[:, :2])
    z = xyz[:, 2]
    h, w = shape
    a = np.empty(shape, np.float32)
    d = np.empty_like(a)
    for r in range(0, h, 128):
        for c in range(0, w, 512):
            sl = np.s_[r : r + 128, c : c + 512]
            rr, cc = np.indices(a[sl].shape, dtype="float64")
            xy = np.column_stack(
                (
                    (t.c + t.a * (cc.ravel() + c + 0.5)),
                    (t.f + t.e * (rr.ravel() + r + 0.5)),
                )
            )
            dist, idx = tree.query(xy, k=8)
            weight = np.maximum(dist, 0.01) ** -2
            val = (weight * z[idx]).sum(1) / weight.sum(1)
            exact = dist[:, 0] < 0.001
            val[exact] = z[idx[exact, 0]]
            a[sl] = val.reshape(rr.shape)
            d[sl] = dist[:, 0].reshape(rr.shape)
    return a, d


def inputs(sar, valid, prior, dist, units):
    out = np.empty((5, *prior.shape), np.float32)
    for j, k in enumerate(STATS["linear_sigma0"]):
        band = np.where(valid, sar[j], 0).astype("float32")
        if units == "linear" and np.any(band < 0):
            raise ValueError("Negative linear intensity. Check NoData and --units.")
        if units == "db":
            band = 10.0 ** (np.clip(band, -100, 30) / 10.0)
        if units in ("linear", "db"):
            band = (np.clip(band, k["p01"], k["p99"]) - k["mean_after_clip"]) / k[
                "std_after_clip"
            ]
        elif units != "standardized":
            raise ValueError("Unknown units.")
        out[j] = np.clip(band, -6, 6) / 3
    out[2] = np.clip((prior - STATS["dem_mean_m"]) / STATS["dem_std_m"], -6, 6) / 3
    out[3] = dist < 0.001
    out[4] = np.clip(dist / 2000, 0, 1)
    out[:, ~valid] = 0
    return out


def write_tif(path, ds, arr, valid, band):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=ds.width,
        height=ds.height,
        count=1,
        dtype="float32",
        crs=ds.crs,
        transform=ds.transform,
        nodata=NODATA,
        compress="deflate",
        predictor=3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(np.where(valid, arr, NODATA).astype("float32"), 1)
        dst.set_band_description(1, band)
        dst.update_tags(1, units="m")
        dst.update_tags(
            SOFTWARE=f"SAPR-Net {__version__}",
            MODEL_CREDIT=__copyright__,
            MODEL_TERMS=__license__,
        )


def metrics(pred, truth):
    e = pred.astype("float64") - truth.astype("float64")
    vg = np.var(truth, dtype=np.float64)
    le = np.percentile(abs(e), [90, 95])
    return {
        "rmse_m": float(np.sqrt(np.mean(e**2))),
        "mae_m": float(np.abs(e).mean()),
        "bias_m": float(e.mean()),
        "std_error_m": float(e.std()),
        "r2": float(1 - np.mean(e**2) / vg) if vg > 0 else None,
        "pearson_r": float(np.corrcoef(pred, truth)[0, 1])
        if vg > 0 and np.var(pred, dtype=np.float64) > 0
        else None,
        "le90_m": float(le[0]),
        "le95_m": float(le[1]),
    }


def blend_window():
    """V48 half-cell sine-squared taper. Floor each axis before multiplying."""
    v = np.sin(np.pi * (np.arange(SIZE, dtype=np.float32) + 0.5) / SIZE) ** 2
    v = np.maximum(v, 0.05)
    return np.outer(v, v).astype(np.float32)


@torch.inference_mode()
def run(
    sar,
    points,
    out,
    units,
    reference=None,
    device="cpu",
    batch=8,
    mode="predict",
    precision="auto",
):
    if mode not in ("predict", "replay") or precision not in ("auto", "fp32", "bf16"):
        raise ValueError("Invalid mode or precision.")
    device = torch.device(device)
    can_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    if precision == "bf16" and device.type != "cpu" and not can_bf16:
        raise ValueError("Select CPU or a CUDA device with BF16 support.")
    bf16 = precision == "bf16" or (can_bf16 and precision == "auto")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    if batch < 1:
        raise ValueError("Batch must be positive.")
    model = load_model(device)
    out = Path(out)
    with rasterio.open(sar) as ds:
        shape = grid(ds)
        if ds.count != 2:
            raise ValueError("Supply one two-band GeoTIFF in VV,VH order.")
        xyz, rc, inside = read_points(
            points, ds, allow_external_only=(mode == "replay")
        )
        print(f"Building IDW from {len(xyz)} points...", flush=True)
        a, d = surfaces(ds.transform, shape, xyz)
        if mode == "predict":
            d[d < 0.001] = 0
        numerator = np.zeros(shape, np.float32)
        denominator = np.zeros(shape, np.float32)
        weights = blend_window()
        windows = [(r, c) for r in starts(ds.height) for c in starts(ds.width)]
        for i in range(0, len(windows), batch):
            xs = []
            items = []
            for r, c in windows[i : i + batch]:
                sl = np.s_[r : r + SIZE, c : c + SIZE]
                m = ds.read(
                    [1, 2],
                    window=Window(c, r, SIZE, SIZE),
                    masked=True,
                    out_dtype="float32",
                )
                good = (~np.ma.getmaskarray(m) & np.isfinite(m.data)).all(0)
                xs.append(inputs(m.data, good, a[sl], d[sl], units))
                items.append((sl, good))
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=bf16
            ):
                q = (
                    model(torch.from_numpy(np.stack(xs)).to(device))
                    .float()
                    .cpu()
                    .numpy()[:, 0]
                )
            if not np.isfinite(q).all():
                raise ValueError("Nonfinite network prediction.")
            for val, (sl, good) in zip(q, items):
                w = weights * good
                gate = np.clip(d[sl] / 90.0, 0, 1).astype(np.float32)
                height = a[sl] + gate * val * 300.0
                numerator[sl] += np.where(good, height, 0).astype(np.float32) * w
                denominator[sl] += w
            if (i // batch) % 25 == 0 or i + batch >= len(windows):
                print(
                    f"{min(i + batch, len(windows))}/{len(windows)} patches", flush=True
                )
        valid = denominator > 0
        if not valid.any():
            raise ValueError("No valid SAR pixels.")
        dem = numerator
        np.divide(numerator, denominator, where=valid, out=dem)
        del denominator, numerator
        at = tuple(rc[inside].T)
        z = xyz[inside, 2].astype("float32")
        if not np.array_equal(a[at], z):
            raise RuntimeError("Prior/anchor mismatch.")
        if mode == "predict":
            dem[at] = z
            valid[at] = True
        seen = valid[at]
        anchor_error = abs(dem[at][seen] - z[seen])
        report = {
            "version": __version__,
            "model_credit": __copyright__,
            "model_license": __license__,
            "mode": mode,
            "batch": batch,
            "precision": "bf16" if bf16 else "fp32",
            "observations_on_valid_cells": int(seen.sum()),
            "max_anchor_error_float32_m": float(anchor_error.max())
            if len(anchor_error)
            else None,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "rasterio": rasterio.__version__,
            "epoch": STATS["epoch"],
            "weights_sha256": STATS["weights_sha256"],
            "units": units,
            "crs": str(ds.crs),
            "shape": list(shape),
            "patches": len(windows),
            "device": str(device),
            "points": len(xyz),
            "anchors_in_grid": int(inside.sum()),
            "valid_cells": int(valid.sum()),
            "anchor_coordinates": "validated and reconstructed at raster cell centres",
            "blend": "outer product of max(sin(pi*(i+0.5)/256)^2,0.05); Float32 height blending",
        }
        if reference:
            with rasterio.open(reference) as ref:
                check_match(ds, ref)
                truth = ref.read(1, masked=True, out_dtype="float32")
                eligible = (
                    valid
                    & (~np.ma.getmaskarray(truth))
                    & np.isfinite(truth.data)
                    & (d >= 90)
                )
                n = int(eligible.sum())
                if not n:
                    raise ValueError("No eligible reference cells at >=90 m.")
                report["evaluation"] = {
                    "cells": n,
                    "idw": metrics(a[eligible], truth.data[eligible]),
                    "saprnet": metrics(dem[eligible], truth.data[eligible]),
                }
        out.mkdir(parents=True, exist_ok=False)
        write_tif(out / "dem.tif", ds, dem, valid, "SAPR-Net elevation (m)")
        write_tif(out / "idw.tif", ds, a, valid, "IDW elevation (m)")
        write_tif(out / "correction.tif", ds, dem - a, valid, "SAPR-Net minus IDW (m)")
        write_tif(out / "distance.tif", ds, d, valid, "Nearest observation (m)")
        return report
