# Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
# All rights reserved except as granted in LICENSE. See NOTICE.md.

"""Small file picker for the same inference command described in README."""

import subprocess
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog


def main():
    root = tk.Tk()
    root.withdraw()
    root.title("SAPR-Net | Mohammadnejad Niazi & Hasanlou")
    if not messagebox.askokcancel(
        "SAPR-Net 1.0.0",
        "Copyright (c) 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.\n\nFor noncommercial research and education under LICENSE. See NOTICE.md for data credits.\n\nContinue to local prediction?",
    ):
        return
    root.attributes("-topmost", True)
    sar = filedialog.askopenfilename(
        title="1. Select the VV, VH two-band radar image",
        filetypes=[("GeoTIFF", "*.tif *.tiff")],
    )
    if not sar:
        return
    units = simpledialog.askstring(
        "2. Backscatter units",
        "Enter linear, db or standardized. Check the image metadata first.",
    )
    if not units:
        return
    units = units.strip().lower()
    if units not in {"linear", "db", "standardized"}:
        messagebox.showerror("Units", "Choose linear, db or standardized.")
        return
    pts = filedialog.askopenfilename(
        title="3. Select elevation points (x_m,y_m,z_m)", filetypes=[("CSV", "*.csv")]
    )
    if not pts:
        return
    dest = filedialog.askdirectory(
        title="4. Select the parent directory for a new result"
    )
    if not dest:
        return
    out = Path(dest) / datetime.now().strftime("SAPR_result_%Y%m%d_%H%M%S_%f")
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "saprnet",
                "--sar",
                sar,
                "--units",
                units,
                "--points",
                pts,
                "--out",
                str(out),
                "--batch",
                "2",
            ],
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except subprocess.CalledProcessError:
        messagebox.showerror(
            "Stopped", "Read the error in the terminal. Do not use partial outputs."
        )
        raise
    messagebox.showinfo("SAPR-Net", f"DEM saved to {out / 'dem.tif'}")


if __name__ == "__main__":
    main()
