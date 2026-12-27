@echo off
rem Copyright (c) 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
rem All rights reserved except as granted by LICENSE. See NOTICE.md.
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
echo SAPR-Net 1.0.0  ^|  Copyright (c) 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou
echo Noncommercial research and education. See LICENSE and NOTICE.md.
set "PYTHON=.venv\Scripts\python.exe"
set "PYTHONPATH="
set "PYTHONHOME="
if exist "%PYTHON%" goto ready
echo Creating a private Python environment...
where py >nul 2>nul
if errorlevel 1 goto fallback
for %%V in (3.12 3.11 3.13 3.10) do (
    py -%%V -c "import struct,sys;sys.exit(struct.calcsize('P')!=8)" >nul 2>nul
    if not errorlevel 1 (
        py -%%V -m venv .venv
        if errorlevel 1 goto failed
        goto ready
    )
)
:fallback
python -c "import struct,sys;sys.exit(not (struct.calcsize('P')==8 and (3,10) <= sys.version_info[:2] <= (3,13)))" >nul 2>nul
if errorlevel 1 goto no_python
python -m venv .venv
if errorlevel 1 goto failed
:ready
"%PYTHON%" -c "import torch, numpy, scipy, rasterio, safetensors" >nul 2>nul
if not errorlevel 1 goto execute
echo Installing dependencies. The first download may take several minutes.
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:execute
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
"%PYTHON%" verify_files.py
if errorlevel 1 goto failed
"%PYTHON%" -m unittest discover -s tests -v
if errorlevel 1 goto failed
set "DEST=study-test-%RANDOM%-%RANDOM%"
"%PYTHON%" check_examples.py --out "%DEST%" --device cpu --precision fp32
if errorlevel 1 goto failed
echo Software tests passed. Inspect %DEST%\comparison.csv for numerical differences.
echo Open each region's core.tif in QGIS.
if errorlevel 1 goto failed
echo Completed.
pause
exit /b 0
:no_python
echo Install 64-bit Python 3.12 or 3.11 with pip, venv and Tk. See WINDOWS.md.
pause
exit /b 1
:failed
echo SAPR-Net stopped. Review the error above. See WINDOWS.md.
pause
exit /b 1
