# Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
# All rights reserved except as granted in LICENSE. See NOTICE.md.

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import torch
from examples.make_demo import build
from saprnet.geo import STATS, inputs, run, starts
from saprnet.network import load_model


class Check(unittest.TestCase):
    def test_weights_and_layout(self):
        net = load_model()
        self.assertEqual(sum(v.numel() for v in net.parameters()), 1960273)
        self.assertEqual(len(starts(5000)), 39)
        self.assertEqual(starts(5000)[-1], 4744)
        self.assertEqual(starts(256), [0])
        self.assertRaises(ValueError, starts, 255)

    def test_inputs(self):
        raw = np.array([[[0.08, 0.16]], [[0.02, 0.04]]], np.float32)
        good = np.ones((1, 2), bool)
        a = np.full((1, 2), 2000)
        d = np.array([[0, 2050]])
        x = inputs(raw, good, a, d, "linear")
        np.testing.assert_allclose(
            x, inputs(10 * np.log10(raw), good, a, d, "db"), atol=2e-6
        )
        std = np.stack(
            [
                (raw[i] - k["mean_after_clip"]) / k["std_after_clip"]
                for i, k in enumerate(STATS["linear_sigma0"])
            ]
        )
        np.testing.assert_allclose(
            x, inputs(std, good, a, d, "standardized"), atol=2e-6
        )
        np.testing.assert_array_equal(x[3:, 0], [[1, 0], [0, 1]])

    def test_mosaic(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            build(p)
            a = run(
                p / "sar.tif",
                p / "points.csv",
                p / "first",
                "linear",
                p / "reference.tif",
            )
            b = run(p / "sar.tif", p / "points.csv", p / "second", "linear")
            self.assertEqual(a["patches"], 4)
            self.assertNotIn("evaluation", b)
            with (
                rasterio.open(p / "first/dem.tif") as dem,
                rasterio.open(p / "second/dem.tif") as same,
                rasterio.open(p / "first/idw.tif") as prior,
                rasterio.open(p / "first/distance.tif") as dist,
            ):
                z = dem.read(1, masked=True)
                np.testing.assert_array_equal(z.data, same.read(1))
                self.assertEqual(z.mask.sum(), 10)
                self.assertEqual(
                    int(((dist.read(1) >= 90) & ~z.mask).sum()),
                    a["evaluation"]["cells"],
                )
                self.assertTrue(np.all(np.isfinite(z.compressed())))
                self.assertGreater(np.max(abs(z - prior.read(1))), 0.1)
                with (p / "points.csv").open() as f:
                    for pt in csv.DictReader(f):
                        ij = dem.index(float(pt["x_m"]), float(pt["y_m"]))
                        self.assertEqual(z[ij], np.float32(pt["z_m"]))
            with (p / "points.csv").open("a") as f:
                f.write("500000,3900000,100\n")
            self.assertRaises(
                ValueError, run, p / "sar.tif", p / "points.csv", p / "bad", "linear"
            )

    def test_blending(self):
        from saprnet.geo import blend_window

        b = blend_window()
        self.assertEqual(b.dtype, np.float32)
        self.assertEqual(b.shape, (256, 256))
        self.assertAlmostEqual(float(b[0, 0]), 0.0025, places=8)
        self.assertAlmostEqual(
            float(b[127, 127]), float(np.sin(np.pi * 127.5 / 256) ** 4), places=6
        )
        np.testing.assert_array_equal(b, b.T)

    def test_replay_honours_radar_mask(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            build(p)
            with (p / "points.csv").open("a") as f:
                f.write("500005,3899995,2014.25\n")
            for mode in ("replay", "predict"):
                report = run(
                    p / "sar.tif", p / "points.csv", p / mode, "linear", mode=mode
                )
                with rasterio.open(p / mode / "dem.tif") as ds:
                    pred = ds.read(1, masked=True)
                    if mode == "predict":
                        self.assertEqual(pred[0, 0], 2014.25)
                        self.assertEqual(report["max_anchor_error_float32_m"], 0)
                    else:
                        self.assertTrue(pred.mask[0, 0])
                        self.assertEqual(report["observations_on_valid_cells"], 30)

    def test_round_trip_grid_centres(self):
        from types import SimpleNamespace

        from rasterio.transform import from_origin
        from saprnet.geo import read_points

        t = from_origin(681225.1213219797, 3929405.047342466, 10, 10)
        grid = SimpleNamespace(transform=t, shape=(512, 512))
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "points.csv"
            p.write_text(
                "x_m,y_m,z_m\n"
                + "".join(
                    f"{t.c + 10 * (c + 0.5):.8f},{t.f - 5:.8f},1800\n"
                    for c in range(-4, 4)
                )
            )
            xyz, rc, inside = read_points(p, grid)
            self.assertEqual(int(inside.sum()), 4)
            np.testing.assert_array_equal(xyz[:, 0], t.c + 10 * (rc[:, 1] + 0.5))
            np.testing.assert_array_equal(xyz[:, 1], np.full(8, t.f - 5))
