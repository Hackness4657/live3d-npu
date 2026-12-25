@echo off
chcp 65001 >nul
echo =====================================================================
echo   Live 3D NPU v2.0 — Consumer Single-EXE Installer Builder
echo   (Supports AMD Ryzen AI XDNA NPU ^& Intel Core Ultra AI Boost NPU)
echo =====================================================================
echo.

if not exist "models\da2_small_224x392.onnx" (
    echo [0/4] 偵測到尚未匯出內建 ONNX 模型，正在自動匯出全部 5 組靜態 ONNX 模型...
    python export_model.py --bundle-installer-models
    if errorlevel 1 (
        echo [提示] 若尚未安裝 torch/transformers，請先執行：pip install torch transformers onnx
        pause
        exit /b 1
    )
)

echo [1/4] 產生品牌多解析度 Windows 圖示 (assets\app.ico)...
python assets\generate_icon.py
if errorlevel 1 (
    echo [錯誤] 圖示產生失敗，請先執行 pip install -r requirements.txt
    pause
    exit /b 1
)

echo [2/4] 確認 PyInstaller 已安裝...
python -m pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    pip install pyinstaller
)

echo [3/4] 開始編譯消費者版 Live3D-NPU.exe ...
python -m PyInstaller Live3D-NPU.spec --clean --noconfirm
if errorlevel 1 (
    echo [錯誤] PyInstaller 編譯失敗！
    pause
    exit /b 1
)

echo.
echo [完成] 可執行檔已產出：dist\Live3D-NPU\Live3D-NPU.exe

echo [4/4] 呼叫 Inno Setup 6 封裝單一消費者安裝檔 (Live3D-NPU-Setup.exe)...
set ISCC="C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if exist %ISCC% (
    %ISCC% installer\Live3D-NPU.iss
    echo [完成] 單一消費者安裝檔已產出：dist\installer\Live3D-NPU-Setup.exe
) else (
    echo [提示] 未偵測到 Inno Setup 6，略過製作 Setup.exe。
    echo        您已可直接執行 dist\Live3D-NPU\Live3D-NPU.exe！
)

echo.
pause
