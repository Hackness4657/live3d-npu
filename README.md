# Live 3D for XREAL Aura — 100% Pure AMD XDNA 2 NPU (Windows 11)

一套專為 **AMD Ryzen AI Max+ 395（Strix Halo / XDNA 2 50 TOPS NPU）** 與 **XREAL Aura** 設計的 **Windows 11 即時 2D 轉 3D（Live 3D）** 程式。

仿照 XREAL 眼鏡端 X1/X1S 的「純 NPU」設計理念：**深度估計、邊緣導向上採樣、多平面立體視圖合成與背景優先補洞全部編譯為 ONNX 計算圖，只交給 AMD XDNA 2 NPU（Vitis AI EP, BF16）運算**；顯示輸出改用原生 Win32 GDI（`StretchDIBits`），**0% GPU 3D/Compute 算力佔用**，把 Radeon 8060S 完整留給遊戲與高碼率影片解碼。

---

## 核心特色

- **100% 純 NPU 雙階段 ONNX 管線（Zero GPU Compute）**
  - **Stage 1（`da2_small_*.onnx`）**：Depth Anything V2 Small 在 XDNA 2 上以原生 **BF16** 推論（無 INT8 深度階梯斷層）。
  - **Stage 2（`mpi_stereo_*.onnx`）**：完全採用 Ryzen AI 1.9.0 官方驗證 `BF16=Y` 算子（`Resize`、`AveragePool`、`Pad`、`Slice`、`Exp`、`Min/Max`、`Concat`）打造 **Fast Guided Filter + 前後序多平面合成（MPI Porter-Duff Over）+ 背景優先遮擋補洞**，直接由 NPU 輸出 Full-SBS 雙眼畫面。
- **Depth 深度調整 & 自動深度（Auto-Depth）**
  - 自動分析畫面景深動態範圍與鏡頭移動速度：平面網頁／特寫鏡頭自動收斂深度防變形，開闊大場景自動展開立體層次；快速運鏡時柔化深度降低暈眩感。
  - 可隨時透過滑桿或 `↑`/`↓` 微調深度，按 `Z` 即時切換「自動深度 / 手動深度」。
- **Pop-out 遠近調整 & 自動匯聚（Auto-Convergence）**
  - **自動匯聚**：即時追蹤畫面中央視覺焦點深度，切鏡時快速自適應、連續鏡頭平滑過渡，符合人眼輻輳舒適度。
  - **Pop-out 遠近微調**：即使在自動匯聚開啟時，仍可透過滑桿或 `←`/`→` 調整前景要「更往前浮出（Pop-out）」或「往螢幕內退遠（Recessed）」。
  - **最大出屏上限（Max Pop-out Cap）**、**左右邊框衝突保護（Window Violation Guard）** 與 **底部字幕／HUD 平面鎖定**。
- **WGC（Windows Graphics Capture）預設擷取**
  - 可鎖定單一視窗（YouTube、MPV、遊戲視窗），主螢幕照常多工不干擾；Windows 11 原生隱藏滑鼠游標與黃色邊框（亦支援 DXGI 整螢幕模式）。
- **全域熱鍵 `Alt + G` & Windows 系統匣常駐**
  - 預設全域開始／離開熱鍵 **`Alt + G`**（無論焦點是否在遊戲或瀏覽器中皆可一鍵開關）。
  - 支援 **隨 Windows 啟動（`HKCU\...\Run`，免系統管理員權限）**、**啟動最小化至系統匣**、**關閉視窗縮至系統匣（Tray）**，並自動儲存所有設定至 `settings.json`。

---

## 系統架構

```text
[Windows 11 來源視窗 / 螢幕]
       │  WGC (windows-capture: 無游標、無黃框、鎖定單一視窗)
       ▼
[AMD XDNA 2 NPU — Stage 1: Depth Anything V2 Small (224×364, BF16)]
       │
       ▼  (微毫秒級低解析度控制層)
[轉場偵測 + 時域平滑 + Auto-Depth + Auto-Convergence + Pop-out 重映射 + 字幕保護]
       │
       ▼
[AMD XDNA 2 NPU — Stage 2: Fast Guided Upsampling + MPI 多平面合成 + 背景優先補洞 (BF16)]
       │  直接輸出 Full-SBS (Left | Right)
       ▼
[Win32 GDI StretchDIBits 無邊框全螢幕 — 0% GPU 運算]
       │  USB4 DP Alt Mode (3840×1200 @ 60Hz)
       ▼
[XREAL Aura (獨立 Full-SBS 3D 模式)] ──► 眼鏡端 X1S 負責 3ms 空間懸停顯示
```

---

## 安裝與快速開始（Windows 11）

### 1. 環境需求
- **處理器**：AMD Ryzen AI Max+ 395（或任何 XDNA 2 / Ryzen AI 300+ 處理器）
- **驅動**：AMD NPU Driver `32.0.203.280` 以上
- **SDK**：安裝 **[AMD Ryzen AI Software 1.9.0](https://ryzenai.docs.amd.com/en/latest/)**（會自動建立含 `VitisAIExecutionProvider` 的 Conda 環境）

### 2. 安裝相依套件
打開 **Ryzen AI 1.9.0 的 Conda 終端機**，進入本專案資料夾：

```powershell
# 注意：請勿重裝 PyPI 版 onnxruntime，以免覆蓋 AMD Vitis AI EP！
pip install -r requirements.txt

# 僅第一次匯出 ONNX 模型時需要（若 Conda 環境尚未安裝）：
pip install torch transformers onnx
```

### 3. 匯出並預編譯 NPU 模型（僅需執行一次）
```powershell
# ZONDISION ZIMO M1 (16:9，深度 224×392 + 單眼 960×540，預設)
python export_model.py --preset zimo_m1 --precompile

# XREAL Aura (16:10，深度 224×364 + 單眼 960×600)
python export_model.py --preset balanced --precompile
```
首次編譯至 XDNA 2 約需 1–3 分鐘，完成後會產生預編譯 `*_ctx.onnx` 與 `npu_cache/`，後續啟動皆為秒開。
可在 `npu_cache/*/*_report.json` 檢查 NPU 算子覆蓋率報告。

### 4. 連接顯示器並啟動

#### 方式 A：ZONDISION ZIMO M1（27" 4K 裸眼 3D 螢幕）
1. 在 ZIMO M1 螢幕端切換至 **SBS 3D 模式**。
2. 執行 `python main.py`（或雙擊 `start_live3d.bat`）：
   - 輸出格式選 **`half_sbs`**，WGC 鎖定你要轉 3D 的影片／遊戲視窗，按 **`Alt + G`** 啟動即可。
   - 內建 `WDA_EXCLUDEFROMCAPTURE` 防無限鏡像；「穿透覆蓋（Click-Through）」預設關閉以避免 DWM 分層掉幀，僅建議有單螢幕穿透需求時再視情況勾選。

#### 方式 B：XREAL Aura（USB4 直連）
1. 以支援視訊的 USB-C 線將 **XREAL Aura** 直連 AI Max+ 395 的 **USB4** 孔（不接 Puck）。
2. 在 Aura 眼鏡 OSD 切換至 **Full-SBS 3D**，並於 Windows 顯示設定將 Aura 延伸螢幕設為 `3840×1200 @ 60Hz`。
3. 執行 `python main.py`，輸出螢幕選 `[2] 3840x1200 (XREAL Aura Full-SBS)`，輸出格式選 **`full_sbs`**，按 **`Alt + G`** 啟動。

```powershell
# 啟動時直接最小化至系統匣（開機啟動預設模式）
python main.py --minimized

# CLI 快速範例（ZIMO M1 單螢幕抓 YouTube）
python main.py --cli --window "YouTube" --output-monitor 1 --output-mode half_sbs --pop-out 0.14
```

---

## 預設全域熱鍵一覽（全部 14 個動作皆可於 GUI「自訂全部熱鍵...」自由修改）

所有熱鍵預設使用 `Alt + 鍵` 避免干擾遊戲 WASD／方向鍵／打字，且為 **Windows 全域熱鍵**（即使焦點在遊戲或瀏覽器中也能直接生效；`ESC` 不會誤關 3D）。

| 預設熱鍵 | 功能 |
| :--- | :--- |
| **`Alt + G`** | **開始／離開 Live 3D（常駐全域熱鍵）** |
| `Alt + ↑` / `Alt + ↓` | 調整 **Depth 深度強度**（`0.00` 平面 ↔ `1.50` 強立體） |
| `Alt + Z` | 切換 **自動深度（Auto-Depth）** 開／關 |
| `Alt + ←` / `Alt + →` | 調整 **Pop-out 遠近**（`←` 往螢幕內退遠 / `→` 往前浮出靠近） |
| `Alt + [` / `Alt + ]` | 調整 **最大出屏安全上限（Max Pop-out Cap）** |
| `Alt + A` | 切換 **自動匯聚（Auto-Convergence）** 開／關 |
| `Alt + W` | 切換 **左右邊框衝突保護（Window Violation Guard）** |
| `Alt + S` | 切換 **底部字幕／HUD 平面鎖定** |
| `Alt + D` | 切換 **深度圖除錯預覽** |
| `Alt + H` | 顯示／隱藏頂部狀態列（HUD） |
| `Alt + R` | 重設所有 3D 參數為預設值 |

---

## 編譯成消費者級 Windows `.exe` 與安裝程式（`Live3D-NPU-Setup.exe`）

本專案已整合 **現代化深色 GUI（CustomTkinter）**、**品牌多解析度 `.ico` 圖示**、**`%LOCALAPPDATA%\Live3D-NPU` 使用者資料隔離**、**PyInstaller 封裝設定** 與 **Inno Setup 安裝精靈**。

### 方式 1：本地一鍵封裝「內含 AMD XDNA 2 NPU 完整版 `.exe`」（推薦）
由於 AMD 官方 `VitisAIExecutionProvider` 與 `vaiml.dll` 屬於 Ryzen AI Software 授權套件，直接在你的 **GPD Win 5（Ryzen AI 1.9.0 Conda 終端機）** 執行即可將 NPU 驅動 DLL 與模型一併封裝成獨立免環境 `.exe`：

```powershell
# 1. （選用）先匯出模型，讓打包腳本順便內建進 .exe
python export_model.py --preset zimo_m1 --precompile

# 2. 雙擊或執行一鍵打包腳本
.\build_windows_exe.bat
```
完成後會自動產出：
- **免安裝版**：`dist\Live3D-NPU\Live3D-NPU.exe`（無黑窗、系統匣常駐）
- **消費者安裝檔**（若本機裝有 Inno Setup 6）：`dist\installer\Live3D-NPU-Setup.exe`（免管理員權限安裝、開始選單捷徑、安裝時可勾選開機自動啟動至系統匣）

### 方式 2：從 GitHub Actions 直接下載自動編譯好的 `.exe`
每次推送至 GitHub 時，[Build Windows Consumer EXE & Installer](.github/workflows/build-windows-exe.yml) 會自動在 `windows-latest` 雲端編譯並於 **Actions → Artifacts** 提供下載：
- `Live3D-NPU-Portable-Win64.zip`（免安裝可攜版）
- `Live3D-NPU-Setup-Win64`（`Live3D-NPU-Setup.exe` 標準 Windows 安裝檔）

---

## 效能調校建議（AI Max+ 395）

- 若想追求最高幀率：改用 `python export_model.py --preset fast --precompile`（單眼 `640×400`），或在 GUI「系統與 NPU 模型」開啟 **「隔幀深度（極速）」**（30fps NPU 深度 + 60fps NPU 立體合成）。
- 若觀看 Netflix / Disney+ 等受 DRM 保護的串流網站出現黑畫面：在瀏覽器設定中關閉「硬體加速」即可正常透過 WGC 擷取。
