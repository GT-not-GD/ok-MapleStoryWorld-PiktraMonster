@echo off
rem PIKTRA grind bot launcher: activates venv, bootstraps it on first run.
cd /d %~dp0
rem cleanup stale template layout (pre-v2 assets) if present
if exist assets\templates rd /s /q assets\templates
if not exist .venv\Scripts\python.exe (
    echo [setup] venv not found. Creating venv and installing dependencies, first run takes a few minutes...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install ok-opencv-minimal openvino-minimal "ok-script[default,qt,ocr,adb]"
) else (
    call .venv\Scripts\activate.bat
)
python -c "import openvino" 2>NUL
if errorlevel 1 (
    echo [setup] installing missing OCR dependency: openvino-minimal ...
    pip install openvino-minimal
)
echo [run] venv: %VIRTUAL_ENV%
python main_debug.py
pause
