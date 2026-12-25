# Live 3D NPU v2.0 — 100% Pure AMD XDNA & Intel AI Boost NPU Spatial 3D Desktop (Windows 11)

一套讓 Windows 11 真正達到 **「Windows is meant to be used in 3D」** 的消費者級 **100% 純 NPU 即時 2D 轉 3D 空間桌面引擎**。

仿照 XREAL 眼鏡端 X1/X1S 晶片的純 NPU 運算哲學：**單目深度估計（Stage 1）與邊緣導向上採樣＋13 層多平面立體合成＋背景優先遮擋補洞（Stage 2）全部編譯為靜態 ONNX 計算圖，100% 交由 NPU 獨立運算**；畫面呈現採用原生 Win32 GDI（`StretchDIBits`），**0% GPU 3D/Compute 算力佔用**，把顯示卡完整留給 3A 遊戲與高幀率影音！

同時完整支援兩大 Windows 11 AI PC NPU 平台與多國語言介面：
- **AMD Ryzen AI NPU（XDNA / XDNA 2）**：例如 **Ryzen AI Max+ 395（50 TOPS）**、Ryzen AI 300、Ryzen 7040/8040（支援 Ryzen AI 1.9 `VitisAIExecutionProvider` 原生 BF16 與 Microsoft Windows ML 2.0 動態 Catalog）。
- **Intel Core Ultra NPU（Intel® AI Boost）**：完整支援 **Core Ultra Series 1（Meteor Lake）**、**Series 2（Lunar Lake 48 TOPS / Arrow Lake）**、**Series 3（Panther Lake）**（內建 OpenVINO™ NPU FP16 原生推論引擎＋Level-Zero 磁碟快取＋Windows ML 2.0 `OpenVINOExecutionProvider`）。
- **7 國語言即時切換（免重啟）**：自動偵測系統語言 ＋ **繁體中文、English、日本語、한국어、简体中文、Español、Deutsch**（含 TrueType 多國語言立體浮空 Toast HUD 與多語系安裝精靈）。

---

## 📦 一鍵安裝（消費者單一安裝檔 `Live3D-NPU-Setup.exe`）

無須安裝 Python、Conda 或 PyTorch！直接前往本倉庫 **[GitHub Releases](https://github.com/Hackness4657/live3d-npu/releases)** 下載單一安裝檔：

1. 下載並雙擊 **`Live3D-NPU-Setup.exe`**（免系統管理員 UAC 權限，已內建全部 5 組預匯出 ONNX 模型與雙平台 NPU 執行期）。
2. 安裝完成啟動後：
   - **ZONDISION ZIMO M1（27" 4K 裸眼 3D 螢幕）**：螢幕開啟 SBS 3D 模式 → 點擊 GUI 內「ZONDISION ZIMO M1」快速預設 → 按 **`Alt + G`** 立即進入全桌面空間 3D！
   - **XREAL Aura（USB4 直連）**：眼鏡切換至 Full-SBS 3D（`3840×1200`） → 點擊「XREAL Aura」快速預設 → 按 **`Alt + G`** 立即進入 3D！

---

## ✨ v2.0 核心亮點

- **真正的「Windows 3D 空間桌面」體驗**
  - **全桌面空間 3D（`wgc_monitor`，預設）**：無須挑選視窗，按下 `Alt + G` 整個 Windows 桌面、開始選單、瀏覽器與視窗立即立體化（內建 `WDA_EXCLUDEFROMCAPTURE` 零無限鏡像）。
  - **自動跟隨當前視窗（`wgc_active`）**：`Alt + Tab` 切換到哪個程式就自動立體化哪個視窗（支援長寬比安全黑邊裁切，絕不變形）。
  - **桌面 UI 文字防扭曲保護（`Alt + T`）**：透過 Sobel 邊緣密度平滑平面鎖定，讓視窗整體擁有立體層次，同時確保瀏覽器、檔案總管與程式碼字體 100% 筆直銳利不波浪晃動。
  - **120Hz 深度貼合 3D 空間游標**：游標以獨立 120Hz 執行緒即時採樣滑鼠下方物體的 3D 視差，自然懸浮於物體表面，徹底解決裸眼 3D 螢幕（ZIMO M1）傳統 2D 游標分裂成兩個游標的問題！
  - **3 大場景模式一鍵切換（`Alt + P` 或系統匣右鍵）**：`🖥️ Windows 3D 桌面` / `🎬 劇院／動畫` / `🎮 遊戲低延遲`。
- **Depth 深度與 Pop-out 遠近 / 自動匯聚**
  - **自動深度（Auto-Depth）＋ 手動深度微調**。
  - **自動匯聚（Auto-Convergence）＋ Pop-out 出屏遠近微調 ＋ 最大出屏安全上限 ＋ 左右邊框衝突保護 ＋ 工作列/字幕平面鎖定**。
- **系統常駐與硬體診斷**
  - 單一實例防重複開啟（重複點擊圖示自動喚醒既有視窗）、隨 Windows 開機啟動、啟動最小化、關閉縮至系統匣。
  - 內建 **AMD / Intel 雙平台 NPU 硬體即時診斷** 與 **「⚡ 一鍵預編譯快取 ＆ NPU 效能測速」**。

---

## ⌨️ 預設全域熱鍵一覽（全部 17 個動作皆可於 GUI 自由錄製修改）

`ESC` **絕不會**離開 3D（避免在 Windows 關閉選單或遊戲按 ESC 時誤退 3D）：

| 預設熱鍵 | 動作說明 |
| :--- | :--- |
| **`Alt + G`** | **開始 ／ 離開 Live 3D（全域常駐熱鍵）** |
| **`Alt + P`** | 切換 **3D 場景模式**（Windows 3D 桌面 ／ 劇院 ／ 遊戲） |
| `Alt + ↑` / `Alt + ↓` | 增加 ／ 減少 **Depth 深度強度** |
| `Alt + Z` | 切換 **自動深度（Auto-Depth）** |
| `Alt + →` / `Alt + ←` | **Pop-out** 往前浮出（更近） ／ 往內退遠（更深） |
| `Alt + ]` / `Alt + [` | 提高 ／ 降低 **最大出屏安全上限** |
| `Alt + A` | 切換 **自動匯聚（Auto-Convergence）** |
| `Alt + T` | 切換 **桌面 UI 文字防扭曲保護** |
| `Alt + W` | 切換 **左右邊框衝突保護（Window Violation Guard）** |
| `Alt + S` | 切換 **底部工作列／字幕／HUD 平面鎖定** |
| `Alt + C` | 切換 **穿透模式下隱藏 Windows 原生 2D 游標**（含防當機自動還原看門狗） |
| `Alt + D` | 切換 **NPU 深度熱力圖預覽** |
| `Alt + H` | 切換 **頂部 3D 狀態列模式**（自動隱藏 Toast ／ 常駐 ／ 關閉） |
| `Alt + R` | 重設所有 3D 參數為桌面舒適預設值 |

---

## 🛠️ 開發者從原始碼執行或自行打包

```powershell
# 1. 安裝介面與擷取套件（Intel Core Ultra 用戶可額外執行 pip install openvino）
pip install -r requirements.txt

# 2. 匯出全部 5 組內建 ONNX 模型（需 torch, transformers, onnx）
python export_model.py --bundle-installer-models

# 3. 直接啟動多國語言 GUI
python main.py

# 4. 本地一鍵打包單一安裝檔 Live3D-NPU-Setup.exe
.\build_windows_exe.bat
```
