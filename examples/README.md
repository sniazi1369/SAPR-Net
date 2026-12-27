# Sample data

**Contains modified Copernicus Sentinel data (2025–2026).** The reported period runs from 2025 through September 2026. SRTM data credit goes to NASA, NGA and mission partners. See [NOTICE.md](../NOTICE.md).

The two mountainous study windows in Iran were extracted from the Sentinel-1 and
SRTM inputs and archived SAPR-Net predictions used in the authors’ study. R042
uses UTM zone 38N and R050 uses UTM zone 39N, both on WGS 84. Each input covers
5.12 × 5.12 km. The archived central area covers 2.56 × 2.56 km.

- `sar.tif` contains two bands, VV and VH, in that order. Both are linear
  sigma-zero intensities standardized using the training statistics. The original
  patch validity masks are encoded by NoData. Use `--units standardized`.
- `points.csv` contains the 1,000 frozen SRTM sample heights for that region in
  the original order, including neighbours outside the crop. Coordinates are in
  metres in the image CRS. Keep all rows for the original IDW context.
- `expected_core.tif` contains only the archived model prediction. It is never a
  network input. No dense SRTM reference is supplied for either real example.

Each crop spans nine overlapping 256 × 256 test patches on the original 10 m
grid. Their top-left offsets on each axis are 2304, 2432 and 2560, zero based.
Only the central 256 × 256 pixels have the full overlap context. The archived
prediction is compared at all valid core cells, without the 90 m exclusion used
when evaluating against SRTM. Archive agreement and scientific evaluation are
different measures.

The separate `synthetic` folder contains algorithmically generated arrays for
software testing, with a matching synthetic reference. It contains no third
study region.

---

Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou. All rights reserved except as granted under [LICENSE](../LICENSE). See [source credits](../NOTICE.md).
