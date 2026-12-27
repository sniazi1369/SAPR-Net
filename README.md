# SAPR-Net

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25696632.svg)](https://doi.org/10.5281/zenodo.25696632)

**Saeed Mohammadnejad Niazi and Mahdi Hasanlou**  
[Research license](LICENSE) · [Citation](CITATION.cff) · [Data credits](NOTICE.md) · [Windows guide](WINDOWS.md)

Free for noncommercial research, teaching and review. Prior written permission is required for commercial use and independent redistribution of the authors’ materials. See the license for exceptions.

**Reconstruct elevations from sparse height observations and Sentinel-1 backscatter.**  
Inference 1.0.0 · 10 m grid · 1,960,273 parameters · CPU or CUDA

SAPR-Net refines a surface interpolated from known heights. The model predicts a local
correction from VV, VH, the interpolated elevation, an observation mask and the distance
to the nearest observation. The correction falls to zero at every supplied cell.

Run the trained model on either of two real examples, on a toy dataset or on a new
region. All inference is local. The release includes epoch-46 weights, normalization
constants and inference code. Training scripts, optimizer state and full regional
rasters are excluded.

![Comparison of elevation maps and replay differences in two study windows](docs/study-crops.png)

Contains modified Copernicus Sentinel data (2025–2026). Elevation samples derive from NASA/NGA SRTM.

## Two real examples

For the first Windows run, double-click **Test_Windows.bat**. It checks the release, runs the software tests and processes both areas. See [WINDOWS.md](WINDOWS.md).


**Windows** — Extract the repository, then double-click **Study_Windows.bat**.
Use Python 3.11 or 3.12 (64 bit). Installation needs internet access on the first run.
The script creates a local environment and runs both examples on CPU in FP32.
Open `core.tif` in each output folder in QGIS. The chart above uses the optional
BF16 run described below.

**Terminal** — Create and activate a Python environment, then run from the repository root.

```bash
python -m pip install -r requirements.txt
python check_examples.py --out study-fp32
```

With a compatible CPU, the following command repeats the BF16 comparison shown above.
It can be slow on CPUs without native BF16 support. For a CUDA run with automatic
precision selection, add `--device cuda --precision auto` to the first example command
and choose a new output directory.

```bash
python check_examples.py --out study-bf16 --precision bf16
```

| Region | Input grid | Points in crop / region | RMS difference, CPU FP32 | RMS difference, CPU BF16 |
|---|---|---:|---:|---:|
| R042 | EPSG:32638 | 10 / 1,000 | 0.534 m | 0.238 m |
| R050 | EPSG:32639 | 7 / 1,000 | 0.605 m | 0.250 m |

Each comparison covers the central 65,536 cells of a 512 × 512 radar window.
The earlier model prediction is opened only after inference. Differences describe
numerical agreement across runs. They provide no independent estimate of terrain
accuracy. The two samples cannot reproduce the full 20-region experiment.

The command writes `comparison.csv`, per-region reports, full crop outputs,
`core.tif` and `difference.tif` (new prediction minus archived prediction).
Use `--region R042` or `--region R050` to select one example.
See [data notes](examples/README.md) and [verification](docs/verification.md).

## Synthetic software test

Use a fresh Python 3.11 or 3.12 environment. Run commands from the folder containing
this README. On Windows, double-click **Demo_Windows.bat** to create a local environment,
install the dependencies and run the CPU example. The first run needs internet access to
install packages, and PyTorch can require a large download. Alternatively, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m saprnet --sar examples/synthetic/sar.tif --units linear --points examples/synthetic/points.csv --reference examples/synthetic/reference.tif --out demo-output --device cpu
```

On Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m saprnet --sar examples/synthetic/sar.tif --units linear --points examples/synthetic/points.csv --reference examples/synthetic/reference.tif --out demo-output --device cpu
```

Open **demo-output/dem.tif** in QGIS. The demo has 384 × 384 cells, 30 known heights,
four overlapping tiles and ten cells masked as NoData. These inputs are synthetic.
Their errors have no bearing on the accuracy of the study. Recreate the inputs with
`python examples/make_demo.py` if needed.

## Predict a new region

On Windows, run **Predict_Windows.bat**. Choose the two-band GeoTIFF, type its units,
select the points CSV and choose an output folder. The picker uses batch size 2.
On other platforms with Tk installed use `python predict_region.py`. For scripted
inference run the following command in the activated environment with a fresh output directory.

```bash
python -m saprnet --sar mydata/vv_vh.tif --units linear --points mydata/points.csv --out my-results
```

| Input | Requirements |
|---|---|
| Radar | A two-band, calibrated, co-registered Sentinel-1 GeoTIFF, VV first and VH second. Use a projected CRS in metres, north-up 10 m cells, at least 256 cells on each axis. Set NoData explicitly. |
| Units | Use `linear` for linear sigma-zero intensity or `db` for sigma-zero power in dB. Use `standardized` only for linear intensities already clipped and standardized with the supplied training statistics, before the final ±6 clipping and division by three. |
| Heights | UTF-8 CSV with columns `x_m,y_m,z_m`. Use easting and northing at pixel centres in the same CRS, and elevations in metres in one consistent vertical datum. At least eight unique finite observations are needed, with at least one inside the raster. |
| Optional reference | A single-band, aligned elevation GeoTIFF in metres specified via `--reference`. The program reads it only after prediction. |

CSV example for the synthetic grid (two rows shown):

```csv
x_m,y_m,z_m
500005,3899995,2014.25
500095,3899845,2019.50
```

Check geolocation and the vertical datum before inference. The software does not calibrate
raw satellite products, register images, convert vertical datums or rasterize arbitrary point locations.
The reader checks pixel-centre alignment within 0.0005 m along each axis and restores
exact centre coordinates to remove CSV round-off in neighbour selection. For point coordinates off the grid, choose a documented rasterization
and aggregation method before using the package. External neighbours are accepted when
aligned to the same grid. They influence interpolation near the edges of a crop.

Use `--device auto` (default), `cpu` or `cuda`. CUDA requires a compatible PyTorch build.
The command line defaults to batches of 8. Automatic precision uses BF16 on supported
CUDA devices and FP32 elsewhere. Select `--precision fp32` to force full precision.
Use `--batch 1` to reduce accelerator memory. CPU memory still scales with grid area.
The implementation keeps full-resolution IDW, distance and accumulation arrays in RAM.

## Outputs

| File | Meaning |
|---|---|
| `dem.tif` | Float32 SAPR-Net elevation in metres with exact input heights in predict mode at observed cells, rounded only to Float32. |
| `idw.tif` | Eight-neighbour inverse-distance-weighted surface in metres. |
| `correction.tif` | Signed elevation change from IDW, in metres. |
| `distance.tif` | Distance to the nearest supplied observation, in metres. |
| `report.json` | Grid size, weight digest, coverage, anchor checks and optional evaluation. |

Missing radar pixels are masked in the output except where an observed height is available.
When a reference is supplied, the two surfaces are scored on the same valid cells at
least 90 m from a sampled height. The report gives RMSE, MAE, signed mean error
(prediction minus reference), and the 90th and 95th percentiles of absolute error.

## Replaying a prepared study crop

For a prepared standardized radar crop, use the frozen observation CSV in its original
order. Example from the root of this folder, using the supplied R042 files.

```bash
python -m saprnet --sar examples/R042/sar.tif --units standardized --points examples/R042/points.csv --mode replay --batch 8 --out my-results
```

The original radar mask must already be encoded as NoData in the two-band image.
For a 512 × 512 crop prepared from nine original tiles, compare rows and columns
`[128:384,128:384]` with the archived 256 × 256 prediction. Only this central area has
the same overlapping contexts as the full mosaic. An archived prediction is a
reproduction check, never independent ground truth. Keep it separate from `--reference`.

The default `predict` mode restores supplied Float32 observations after blending.
`replay` retains the weighted Float32 result and radar coverage exactly as computed,
so it can show sub-millimetre rounding differences at observations. It also permits
a crop with all anchors outside its bounds. Check the CRS carefully in that case.

## Scope of the evidence

The training data cover mountainous regions in Iran. The research protocol used 1,000
SRTM heights per nominal 50 × 50 km region. Results with other sampling patterns, sensors,
regions or vertical datums require independent validation. A 10 m grid describes output
spacing. Independent checks are needed for physical terrain accuracy, effective resolution
and hydrologic use.

See [verification notes](docs/verification.md) for the architecture, checksums and limits
of reproduction. Run `python -m unittest discover -s tests -v` in the active environment.

**Associated manuscript**  
Saeed Mohammadnejad Niazi and Mahdi Hasanlou. *SAPR-Net: Anchor-Preserving Residual
Learning for Mountainous DEM Reconstruction Using Sparse SRTM Elevations and Sentinel-1 Backscatter.*

## Citation and permissions

Please cite this software when reporting results.

> Mohammadnejad Niazi, S., & Hasanlou, M. (2026). *SAPR-Net: Pretrained Inference for Mountainous DEM Reconstruction* (Version 1.0.0) [Computer software].

Use the version actually tested. The manuscript above is identified by its working
title. A publication DOI has not been supplied. Credit the original data providers
when applicable. For permission to use the software commercially or redistribute
the weights independently, contact the authors through the original repository.

**Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.** All rights
reserved except as granted by the [license](LICENSE). The authors claim no rights
in third-party data or software. See [NOTICE.md](NOTICE.md).

This release supports pretrained inference. The authors plan a separate release
of the full research package after publication of the associated article.
