@echo off
chcp 65001 >nul
echo ============================================================
echo   Live 3D (ZIMO M1 / XREAL Aura) — Pure AMD XDNA 2 NPU
echo ============================================================
echo.
echo [提示] 請在 AMD Ryzen AI Software 1.9.0 的 Conda 終端機中執行本腳本。
echo.

if not exist "models\da2_small_224x392.onnx" (
    if not exist "models\da2_small_224x364.onnx" (
        echo [首次啟動] 偵測到尚未匯出 NPU 模型，開始自動匯出 ZIMO M1 16:9 預設並編譯至 XDNA 2 NPU...
        python export_model.py --preset zimo_m1 --precompile
        if errorlevel 1 (
            echo [錯誤] 模型匯出或編譯失敗，請確認已啟用 Ryzen AI 1.9.0 Conda 環境。
            pause
            exit /b 1
        )
    )
)

python main.py
pause
