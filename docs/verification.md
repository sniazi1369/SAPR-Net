# Verification record

## Model provenance

| Item | Value |
|---|---|
| Architecture | V48_SPARSE_PRIOR_SAR_RESIDUAL_UNET5_V1 |
| Selected checkpoint | Epoch 46, matching the test configuration |
| Original checkpoint SHA-256 | abd099108c2a928062cbd94ae484891140db0dd832f1f12ae3d7f00b5c96b8d2 |
| Inference safetensors SHA-256 | 2e25f4c7ffe68d6496b0211f014a2471d87d93a4856f319039f8a64dc6c65702 |
| State | 72 finite Float32 tensors, 1,960,273 parameters |
| Normalization | Fit on 94 training regions. The 20 listed test regions are disjoint. |

Version 1.0.0 adds copyright and licensing metadata to the weight container. All 72 tensors and all normalization constants are unchanged from 0.3.0.

The original checkpoint checksum matched the SHA-256 recorded by the final test run.
The packaged file retains only network tensors and descriptive metadata. All tensor names, shapes, dtypes
and values were compared with the checkpoint and were equal. The different file hashes
reflect the different formats and contents. Keep the original checkpoint separately.

## Inference details

1. Clip linear VV and VH to each training band's 1st and 99th percentiles. Subtract
   the corresponding training mean and divide by its standard deviation. Full constants
   are in `weights/preprocessing.json`.
2. Interpolate heights using eight neighbours with inverse squared distance and a 0.01 m
   floor. At observations use their measured height. Standardize the interpolated heights
   using 2024.503810554576 m and 526.9302120489534 m as the mean and standard deviation.
3. Clip each standardized band to [−6, 6] and divide by 3. Append the binary observation
   mask and nearest-point distance divided by 2,000 m, capped at 1. Zero the five features
   at invalid pixels.
4. Process 256 × 256 tiles in row-major order, with stride 128 and the last tile
   aligned to each edge. On each tile calculate the height in metres as
   `IDW + clip(distance / 90, 0, 1) * q * 300`, where q is the dimensionless output.
5. For each axis use `v[i] = max(sin(pi * (i + 0.5) / 256)^2, 0.05)` for i = 0…255.
   Multiply the two axis weights. The corner weight is 0.0025. Accumulate weighted
   heights and valid weights in Float32, then divide where weight is positive.
6. Replay keeps this result. Prediction mode sets distances below 0.001 m to zero,
   restores the supplied heights on the grid and includes them even if SAR is missing.
   The report records the largest absolute discrepancy at valid observations.

## Verification of the final V48 inference code

The final test script had SHA-256
`7d448cc2839fc6f47c8f4db2dd59aae6f952e77c11f5506996207a289d4cb888`.
Its launcher specified a batch size of eight. This release replaces the provisional
Hann window and Float64 correction accumulation in 0.1.0 with the V48 calculations
described above. The original script reads standardized linear VV and VH from
bands 3 and 4, uses band 7 for validity and checks band 5 for finite, non-NoData
status. Band 5 elevations never enter the network. A two-band input for replay must
encode the resulting joint mask. General prediction uses the supplied radar mask alone.

### Checks completed on CPU

- Linux, Python 3.12, PyTorch 2.8.0+cpu, NumPy 2.3.5, SciPy 1.17.0,
  Rasterio 1.5.2 and safetensors 0.8.0. Two random inputs of size 5 × 256 × 256
  produced identical network outputs with the original and packaged models.
- Two synthetic 512 × 512 fixtures used grid transforms from the R042 and R050
  indexes, nine overlapping patches each, masks and 1,000 synthetic regional
  observations each. The original prior and inference routines ran with the original
  network class and checkpoint. Replay used the packaged model. Coverage matched,
  and the maximum absolute difference in height was 0 m over 524,000 valid cells.
  IDW and distance values also matched. These are software checks, not regional
  accuracy measurements. Weighted Float32 arithmetic produced up to 0.0004883 m
  of rounding at synthetic anchor cells in replay.
- The standalone demo retains all 30 observations. Supplying the optional reference
  leaves the output unchanged. The two study indexes each contain 1,521 windows for
  a 5,000 × 5,000 grid ending at offset 4,744.

## Real study windows verified for version 0.3.0 and retained in 1.0.0

Before adding release metadata, the six sample files matched the SHA-256 digests in the supplied inventory.
For each region, we reconstructed the inputs of nine patches from the two
standardized bands and the joint validity mask. The source inference routines
used the original model and checkpoint. The package used the exported weights.
The comparison used the same cell centres, CPU, batch size 8 and input order.

In separate FP32 and BF16 runs, the package and the original inference routines
agreed cell for cell across both 512 × 512 crops (524,288 values per precision).
This controlled comparison uses reconstituted patches and the same runtime.
It does not rerun the original full scenes or certify CUDA behaviour.

### Comparison with historical predictions

For each run, subtract the stored prediction from the replay in the central
256 × 256 window. All 65,536 cells were valid in each comparison.

| Region | CPU arithmetic | RMS (m) | Mean absolute (m) | Signed mean (m) | 95th absolute (m) | Max absolute (m) |
|---|---|---:|---:|---:|---:|---:|
| R042 | FP32 | 0.5338 | 0.3738 | +0.2296 | 1.1803 | 2.2924 |
| R050 | FP32 | 0.6050 | 0.4730 | −0.4248 | 1.1746 | 2.4890 |
| R042 | BF16 | 0.2382 | 0.1687 | +0.0322 | 0.5244 | 1.5649 |
| R050 | BF16 | 0.2497 | 0.1762 | +0.0241 | 0.5308 | 1.7761 |

The historical arrays were not reproduced bit for bit. BF16 autocast on the
test CPU reduced the discrepancy on these crops. Original device settings,
batch composition, library versions and floating-point kernels may affect the
result. No model parameters or predictions were fitted to the archived values.
Native Windows and CUDA execution remain untested.

### Why reconstruct pixel centres?

The source sampler calculated observation coordinates from the affine transform
before writing decimal CSV values. At equidistant samples, even decimal rounding
can affect the last IDW neighbour. Compared with reading rounded coordinates
literally, restoring validated pixel centres changed IDW by more than 0.001 m at
38 cells in R042 and 10 cells in R050. All of these had equal distances to the
eighth and ninth neighbour. The maximum absolute FP32 difference from the archive
in the cores dropped from 21.946 to 2.292 m and from 16.177 to 2.489 m respectively.
Point order, elevations and model weights were unchanged.

---

Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou. All rights reserved except as granted under [LICENSE](../LICENSE). See [source credits](../NOTICE.md).
