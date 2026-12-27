# SAPR-Net 1.0.0 for Windows

**Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.** All rights
reserved except as granted under [LICENSE](LICENSE). See [source credits](NOTICE.md).

## First run

1. Extract the entire ZIP into a short, writable local path such as `C:\SAPR-Net`.
   Keep the files together. Do not start a batch file inside the ZIP viewer.
2. Use 64-bit Python 3.12 or 3.11 with pip, venv and Tk. The launchers prefer
   3.12, then 3.11, and also recognize 3.13 or 3.10. You can install 3.12
   alongside an older interpreter. Your other Python environments stay separate.
3. Double-click **Test_Windows.bat**. On the first run, leave the console open
   while dependencies are installed. PyTorch can be a large download. Subsequent
   runs reuse the local `.venv`. The test uses CPU and FP32. No account, WSL,
   separate checkpoint or training step is needed.
4. Look for the release checksum count, the unit test result `OK`, and both
   regions in `study-test-...\comparison.csv`. The test checks the release files
   and runs both sample reconstructions. Inspect the reported differences
   separately. They do not measure error against the ground.
5. In QGIS, open `R042\core.tif` and `R050\core.tif` under that output folder.
   Open `difference.tif` to inspect the signed difference from the earlier model.

The baseline Linux CPU test gave RMS differences of approximately 0.534 m and
0.605 m against the two archived cores. Each comparison must have 65,536 cells.
Hardware and library versions can change the last digits. A large deviation,
a missing region or a different count warrants checking the input files,
versions and precision before relying on the output.

| Launcher | Purpose |
|---|---|
| `Test_Windows.bat` | Check the original release files, run the tests and replay both samples. |
| `Study_Windows.bat` | Replay both study windows without repeating the file and unit tests. |
| `Demo_Windows.bat` | Run the synthetic software example. |
| `Predict_Windows.bat` | Choose your own two-band radar GeoTIFF, backscatter units, CSV and destination. |

## If a run stops

- **No Python** — Install a supported 64-bit interpreter and reopen the batch file.
- **Package download fails** — Check network access and free space. Reopen the same launcher.
- **File check fails** — Use a clean extraction. The manifest checks exact release bytes,
  including documentation. Keep your own edits and data in another folder.
- **Memory pressure** — Run the command below in PowerShell from the extracted
  folder after the environment has been created. Choose a new output directory
  each time. This uses a smaller batch and may give slightly different rounding.

```powershell
.\.venv\Scripts\python.exe check_examples.py --out study-small --batch 1 --device cpu
```

The check compares files with the packaged manifest. It is not a digital signature.
All inference is local. The launchers do not upload data, outputs or reports.

## راهنمای کوتاه فارسی

کل فایل را از حالت فشرده خارج کنید. در ویندوز، پایتون ۶۴ بیتی نسخه ۳٫۱۲ یا ۳٫۱۱ پیشنهاد می‌شود.
برای شروع فایل **Test_Windows.bat** را اجرا کنید. نصب اولیهٔ کتابخانه‌ها به اینترنت نیاز دارد.
پس از نمایش **OK** منتظر پایان اجرای هر دو منطقه بمانید. در پوشهٔ جدیدی که نام آن با
`study-test-` شروع می‌شود، فایل `comparison.csv` را بررسی کنید. هر منطقه باید ۶۵٬۵۳۶ سلول مقایسه‌شده داشته باشد.
برای کار با تصویر خودتان فایل **Predict_Windows.bat** را اجرا کنید. تصویر دو باند VV و VH و نقاط ارتفاعی هم‌مرجع لازم است.
برای انتشار از پوشهٔ تازه استخراج‌شده استفاده کنید تا محیط پایتون، داده‌های شخصی و نتایج آزمایش وارد مخزن نشوند.
