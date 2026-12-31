"""Multi-Language Internationalization (i18n) Engine for Live 3D NPU.

Supports automatic Windows OS language detection plus instant live switching across:
  - `zh_TW` : 繁體中文 (Traditional Chinese)
  - `en`    : English
  - `ja`    : 日本語 (Japanese)
  - `ko`    : 한국어 (Korean)
  - `zh_CN` : 简体中文 (Simplified Chinese)
  - `es`    : Español (Spanish)
  - `de`    : Deutsch (German)
"""
from __future__ import annotations

import ctypes
import locale
import sys
from typing import Callable, Dict, List, Tuple

# Ordered list of (lang_code, native_display_name)
SUPPORTED_LANGUAGES: List[Tuple[str, str]] = [
    ("auto", "🌐 Auto (System)"),
    ("zh_TW", "繁體中文"),
    ("en", "English"),
    ("ja", "日本語"),
    ("ko", "한국어"),
    ("zh_CN", "简体中文"),
    ("es", "Español"),
    ("de", "Deutsch"),
]

LANGUAGE_CODES = {code for code, _ in SUPPORTED_LANGUAGES}

FONT_BY_LANG: Dict[str, str] = {
    "zh_TW": "Microsoft JhengHei UI",
    "zh_CN": "Microsoft YaHei UI",
    "ja": "Yu Gothic UI",
    "ko": "Malgun Gothic",
    "en": "Segoe UI",
    "es": "Segoe UI",
    "de": "Segoe UI",
}


def detect_system_language() -> str:
    """Detect user's Windows UI language and map to the closest supported language code."""
    if sys.platform == "win32":
        try:
            lang_id = int(ctypes.windll.kernel32.GetUserDefaultUILanguage())
            primary = lang_id & 0x3FF
            sublang = (lang_id >> 10) & 0x3F
            if primary == 0x04:  # Chinese
                # 0x01 = TW, 0x03 = HK, 0x05 = MO -> Traditional; others -> Simplified
                return "zh_TW" if sublang in (0x01, 0x03, 0x05) else "zh_CN"
            if primary == 0x11:
                return "ja"
            if primary == 0x12:
                return "ko"
            if primary == 0x0A:
                return "es"
            if primary == 0x07:
                return "de"
            if primary == 0x09:
                return "en"
        except Exception:
            pass

    try:
        loc = (locale.getlocale()[0] or locale.getdefaultlocale()[0] or "").lower()
    except Exception:
        loc = ""

    if loc.startswith(("zh_tw", "zh-tw", "zh_hk", "zh-hk", "zh_mo", "zh_hant")):
        return "zh_TW"
    if loc.startswith("zh"):
        return "zh_CN"
    if loc.startswith("ja"):
        return "ja"
    if loc.startswith("ko"):
        return "ko"
    if loc.startswith("es"):
        return "es"
    if loc.startswith("de"):
        return "de"
    return "en"


_CURRENT_PREF: str = "auto"
_RESOLVED_LANG: str = detect_system_language()
_LISTENERS: List[Callable[[str], None]] = []


def resolve_lang(code: str) -> str:
    if not code or code == "auto" or code not in LANGUAGE_CODES:
        return detect_system_language()
    return code


def set_language(code: str) -> str:
    """Set language preference ('auto' or explicit locale code) and notify listeners."""
    global _CURRENT_PREF, _RESOLVED_LANG
    _CURRENT_PREF = code if code in LANGUAGE_CODES else "auto"
    _RESOLVED_LANG = resolve_lang(_CURRENT_PREF)
    for cb in list(_LISTENERS):
        try:
            cb(_RESOLVED_LANG)
        except Exception:
            pass
    return _RESOLVED_LANG


def get_language_pref() -> str:
    return _CURRENT_PREF


def get_language() -> str:
    return _RESOLVED_LANG


def get_ui_font() -> str:
    return FONT_BY_LANG.get(_RESOLVED_LANG, "Segoe UI")


def add_language_listener(cb: Callable[[str], None]) -> None:
    if cb not in _LISTENERS:
        _LISTENERS.append(cb)


def remove_language_listener(cb: Callable[[str], None]) -> None:
    if cb in _LISTENERS:
        _LISTENERS.remove(cb)


# Master translation catalog: key -> {lang: string}
TRANSLATIONS: Dict[str, Dict[str, str]] = {
    # App branding & window title
    "app_window_title": {
        "zh_TW": "Live 3D NPU — AMD / Intel 純 NPU 即時 2D 轉 3D 空間桌面",
        "en": "Live 3D NPU — Pure AMD & Intel NPU Real-Time 3D Spatial Desktop",
        "ja": "Live 3D NPU — AMD / Intel 純NPU リアルタイム2D→3D空間デスクトップ",
        "ko": "Live 3D NPU — AMD / Intel 순수 NPU 실시간 2D→3D 공간 데스크톱",
        "zh_CN": "Live 3D NPU — AMD / Intel 纯 NPU 实时 2D 转 3D 空间桌面",
        "es": "Live 3D NPU — Escritorio Espacial 3D en Tiempo Real (100% NPU AMD / Intel)",
        "de": "Live 3D NPU — Echtzeit-2D-zu-3D Spatial Desktop (100% AMD & Intel NPU)",
    },
    "app_subtitle": {
        "zh_TW": "AMD XDNA 2 ＆ Intel AI Boost 純 NPU",
        "en": "100% Pure NPU (AMD XDNA & Intel)",
        "ja": "AMD XDNA ＆ Intel AI Boost 純NPU",
        "ko": "AMD XDNA & Intel AI Boost 순수 NPU",
        "zh_CN": "AMD XDNA 2 & Intel AI Boost 纯 NPU",
        "es": "Motor 100% NPU (AMD XDNA e Intel)",
        "de": "100% Reine NPU (AMD XDNA & Intel)",
    },
    "status_standby": {
        "zh_TW": "● 待命中 (0% GPU)",
        "en": "● Standby (0% GPU)",
        "ja": "● 待機中 (0% GPU)",
        "ko": "● 대기 중 (0% GPU)",
        "zh_CN": "● 待命中 (0% GPU)",
        "es": "● En espera (0% GPU)",
        "de": "● Bereit (0% GPU)",
    },
    "status_running": {
        "zh_TW": "● 3D 執行中 (純 NPU)",
        "en": "● Live 3D Active (Pure NPU)",
        "ja": "● 3D 実行中 (純NPU)",
        "ko": "● 3D 실행 중 (순수 NPU)",
        "zh_CN": "● 3D 运行中 (纯 NPU)",
        "es": "● 3D Activo (100% NPU)",
        "de": "● Live 3D Aktiv (Reine NPU)",
    },
    "nav_home": {
        "zh_TW": "📺  空間桌面與顯示",
        "en": "📺  Spatial Desktop & Display",
        "ja": "📺  空間デスクトップと表示",
        "ko": "📺  공간 데스크톱 및 디스플레이",
        "zh_CN": "📺  空间桌面与显示",
        "es": "📺  Escritorio 3D y Pantalla",
        "de": "📺  3D-Desktop & Anzeige",
    },
    "nav_tuning": {
        "zh_TW": "🎚️  3D 景深與匯聚",
        "en": "🎚️  3D Depth & Pop-Out",
        "ja": "🎚️  3D深度とポップアウト",
        "ko": "🎚️  3D 깊이 및 팝아웃",
        "zh_CN": "🎚️  3D 景深与汇聚",
        "es": "🎚️  Profundidad 3D y Pop-Out",
        "de": "🎚️  3D-Tiefe & Pop-Out",
    },
    "nav_hotkeys": {
        "zh_TW": "⌨️  自訂全部熱鍵",
        "en": "⌨️  Custom Hotkeys",
        "ja": "⌨️  ホットキー設定",
        "ko": "⌨️  단축키 설정",
        "zh_CN": "⌨️  自定义全部热键",
        "es": "⌨️  Atajos Globales",
        "de": "⌨️  Tastenkürzel",
    },
    "nav_system": {
        "zh_TW": "⚙️  系統與 NPU 診斷",
        "en": "⚙️  System & NPU Engine",
        "ja": "⚙️  システムとNPU診断",
        "ko": "⚙️  시스템 및 NPU 진단",
        "zh_CN": "⚙️  系统与 NPU 诊断",
        "es": "⚙️  Sistema y Motor NPU",
        "de": "⚙️  System & NPU-Diagnose",
    },
    "btn_start_live": {
        "zh_TW": "啟動 Live 3D ({hk})",
        "en": "Start Live 3D ({hk})",
        "ja": "Live 3D 開始 ({hk})",
        "ko": "Live 3D 시작 ({hk})",
        "zh_CN": "启动 Live 3D ({hk})",
        "es": "Iniciar Live 3D ({hk})",
        "de": "Live 3D starten ({hk})",
    },
    "btn_stop_live": {
        "zh_TW": "停止 Live 3D ({hk})",
        "en": "Stop Live 3D ({hk})",
        "ja": "Live 3D 停止 ({hk})",
        "ko": "Live 3D 중지 ({hk})",
        "zh_CN": "停止 Live 3D ({hk})",
        "es": "Detener Live 3D ({hk})",
        "de": "Live 3D stoppen ({hk})",
    },
    "btn_minimize_tray": {
        "zh_TW": "縮小至系統匣",
        "en": "Minimize to System Tray",
        "ja": "タスクトレイに最小化",
        "ko": "시스템 트레이로 최소화",
        "zh_CN": "最小化到系统托盘",
        "es": "Minimizar a la bandeja",
        "de": "In Systemleiste minimieren",
    },
    "lbl_language": {
        "zh_TW": "🌐 介面語言",
        "en": "🌐 Language",
        "ja": "🌐 表示言語",
        "ko": "🌐 언어 (Language)",
        "zh_CN": "🌐 界面语言",
        "es": "🌐 Idioma",
        "de": "🌐 Sprache",
    },
    "not_set": {
        "zh_TW": "未設定",
        "en": "Unbound",
        "ja": "未設定",
        "ko": "미설정",
        "zh_CN": "未设置",
        "es": "Sin asignar",
        "de": "Nicht belegt",
    },

    # Scene Profiles
    "profile_desktop": {
        "zh_TW": "🖥️ Windows 3D 桌面",
        "en": "🖥️ Windows 3D Desktop",
        "ja": "🖥️ Windows 3Dデスクトップ",
        "ko": "🖥️ Windows 3D 데스크톱",
        "zh_CN": "🖥️ Windows 3D 桌面",
        "es": "🖥️ Escritorio 3D Windows",
        "de": "🖥️ Windows 3D-Desktop",
    },
    "profile_cinema": {
        "zh_TW": "🎬 劇院／動畫",
        "en": "🎬 Cinema & Anime",
        "ja": "🎬 シネマ・アニメ",
        "ko": "🎬 시네마 / 애니메이션",
        "zh_CN": "🎬 影院／动画",
        "es": "🎬 Cine y Anime",
        "de": "🎬 Kino & Anime",
    },
    "profile_gaming": {
        "zh_TW": "🎮 遊戲低延遲",
        "en": "🎮 Gaming Low-Latency",
        "ja": "🎮 ゲーム低遅延",
        "ko": "🎮 게이밍 저지연",
        "zh_CN": "🎮 游戏低延迟",
        "es": "🎮 Juegos Baja Latencia",
        "de": "🎮 Gaming (Niedrige Latenz)",
    },

    # Tab 1: Home / Spatial Desktop & Display
    "card_device_presets": {
        "zh_TW": "快速 3D 顯示裝置預設（一鍵最佳化解析度與格式）",
        "en": "Quick 3D Display Presets (One-Click Format & Aspect Ratio)",
        "ja": "3Dディスプレイ クイックプリセット（ワンクリック最適化）",
        "ko": "빠른 3D 디스플레이 프리셋 (원클릭 포맷 최적화)",
        "zh_CN": "快速 3D 显示设备预设（一键优化分辨率与格式）",
        "es": "Ajustes Rápidos de Pantalla 3D (Formato y Proporción en 1 Clic)",
        "de": "3D-Display-Schnellprofile (Format & Seitenverhältnis mit 1 Klick)",
    },
    "preset_zimo": {
        "zh_TW": "ZONDISION ZIMO M1\n27\" 4K 裸眼 (Half-SBS 16:9)",
        "en": "ZONDISION ZIMO M1\n27\" 4K Glasses-Free (Half-SBS)",
        "ja": "ZONDISION ZIMO M1\n27\" 4K 裸眼立体視 (Half-SBS)",
        "ko": "ZONDISION ZIMO M1\n27\" 4K 무안경 3D (Half-SBS)",
        "zh_CN": "ZONDISION ZIMO M1\n27\" 4K 裸眼 (Half-SBS 16:9)",
        "es": "ZONDISION ZIMO M1\n27\" 4K Sin Gafas (Half-SBS)",
        "de": "ZONDISION ZIMO M1\n27\" 4K Brillenlos (Half-SBS)",
    },
    "preset_aura": {
        "zh_TW": "XREAL Aura\nUSB4 直連 (Full-SBS 16:10)",
        "en": "XREAL Aura\nUSB4 Direct (Full-SBS 16:10)",
        "ja": "XREAL Aura\nUSB4 直結 (Full-SBS 16:10)",
        "ko": "XREAL Aura\nUSB4 직결 (Full-SBS 16:10)",
        "zh_CN": "XREAL Aura\nUSB4 直连 (Full-SBS 16:10)",
        "es": "XREAL Aura\nUSB4 Directo (Full-SBS 16:10)",
        "de": "XREAL Aura\nUSB4 Direkt (Full-SBS 16:10)",
    },
    "preset_anaglyph": {
        "zh_TW": "紅藍 3D 預覽\n免 3D 螢幕快速測試",
        "en": "Red/Cyan Anaglyph\nPreview on Any 2D Screen",
        "ja": "赤青アナグリフ 3D\n通常モニターでプレビュー",
        "ko": "적청 애너글리프 3D\n일반 모니터 미리보기",
        "zh_CN": "红蓝 3D 预览\n无需 3D 屏幕快速测试",
        "es": "Anaglifo Rojo/Cian\nVista previa en monitor 2D",
        "de": "Rot/Cyan-Anaglyph\nVorschau auf jedem 2D-Monitor",
    },
    "card_scene_profile": {
        "zh_TW": "3D 場景模式（為 Windows 日常文字辦公、觀影或遊戲自動調校）",
        "en": "3D Scene Profile (Tuned for Windows Desktop Text, Movies, or Games)",
        "ja": "3Dシーンモード（Windowsデスクトップ文字・映画・ゲーム最適化）",
        "ko": "3D 장면 프로필 (Windows 데스크톱 텍스트 / 영화 / 게임 최적화)",
        "zh_CN": "3D 场景模式（为 Windows 日常文字办公、观影或游戏自动调校）",
        "es": "Perfil de Escena 3D (Optimizado para Texto Windows, Cine o Juegos)",
        "de": "3D-Szenenprofil (Optimiert für Windows-Text, Filme oder Spiele)",
    },
    "card_capture_source": {
        "zh_TW": "Windows 3D 空間桌面擷取模式（預設 WGC）",
        "en": "Windows 3D Spatial Capture Mode (WGC Primary)",
        "ja": "Windows 3D 空間キャプチャモード（標準 WGC）",
        "ko": "Windows 3D 공간 캡처 모드 (기본 WGC)",
        "zh_CN": "Windows 3D 空间桌面捕获模式（默认 WGC）",
        "es": "Modo de Captura Espacial 3D de Windows (WGC)",
        "de": "Windows 3D-Spatial-Aufnahmemodus (Standard WGC)",
    },
    "cap_mode_desktop": {
        "zh_TW": "全桌面空間 3D",
        "en": "Full Spatial Desktop",
        "ja": "全画面空間デスクトップ",
        "ko": "전체 공간 데스크톱",
        "zh_CN": "全桌面空间 3D",
        "es": "Escritorio 3D Completo",
        "de": "Vollbild 3D-Desktop",
    },
    "cap_mode_active": {
        "zh_TW": "自動跟隨當前視窗",
        "en": "Auto-Follow Active App",
        "ja": "アクティブ窓を自動追従",
        "ko": "활성 창 자동 추적",
        "zh_CN": "自动跟随当前窗口",
        "es": "Seguir Ventana Activa",
        "de": "Aktives Fenster folgen",
    },
    "cap_mode_window": {
        "zh_TW": "鎖定單一視窗",
        "en": "Single App Window",
        "ja": "指定ウィンドウ固定",
        "ko": "단일 창 고정",
        "zh_CN": "锁定单一窗口",
        "es": "Ventana Específica",
        "de": "Einzelnes Fenster",
    },
    "cap_mode_dxgi": {
        "zh_TW": "DXGI 整螢幕",
        "en": "DXGI Monitor",
        "ja": "DXGI 全画面",
        "ko": "DXGI 전체 화면",
        "zh_CN": "DXGI 整屏幕",
        "es": "Pantalla DXGI",
        "de": "DXGI-Monitor",
    },
    "lbl_target_window": {
        "zh_TW": "目標視窗",
        "en": "Target App",
        "ja": "対象ウィンドウ",
        "ko": "대상 창",
        "zh_CN": "目标窗口",
        "es": "Ventana",
        "de": "Zielfenster",
    },
    "btn_refresh": {
        "zh_TW": "重整",
        "en": "Refresh",
        "ja": "更新",
        "ko": "새로고침",
        "zh_CN": "刷新",
        "es": "Actualizar",
        "de": "Aktualisieren",
    },
    "lbl_source_monitor": {
        "zh_TW": "來源螢幕",
        "en": "Source Screen",
        "ja": "入力モニター",
        "ko": "원본 모니터",
        "zh_CN": "来源屏幕",
        "es": "Pantalla Origen",
        "de": "Quellmonitor",
    },
    "card_output_cursor": {
        "zh_TW": "3D 輸出顯示與空間立體游標",
        "en": "3D Output Display & Depth-Snapped Spatial Cursor",
        "ja": "3D出力ディスプレイと空間立体カーソル",
        "ko": "3D 출력 디스플레이 및 공간 입체 커서",
        "zh_CN": "3D 输出显示与空间立体光标",
        "es": "Pantalla de Salida 3D y Cursor Espacial",
        "de": "3D-Ausgabe & Tiefen-angepasster 3D-Cursor",
    },
    "lbl_output_monitor": {
        "zh_TW": "輸出螢幕",
        "en": "3D Display",
        "ja": "出力モニター",
        "ko": "출력 모니터",
        "zh_CN": "输出屏幕",
        "es": "Pantalla 3D",
        "de": "3D-Monitor",
    },
    "lbl_stereo_format": {
        "zh_TW": "立體格式",
        "en": "3D Format",
        "ja": "3D方式",
        "ko": "3D 포맷",
        "zh_CN": "立体格式",
        "es": "Formato 3D",
        "de": "3D-Format",
    },
    "sw_windowed_preview": {
        "zh_TW": "視窗預覽模式",
        "en": "Windowed Preview",
        "ja": "ウィンドウ表示",
        "ko": "창 모드 미리보기",
        "zh_CN": "窗口预览模式",
        "es": "Vista en Ventana",
        "de": "Fenstervorschau",
    },
    "sw_stereo_cursor": {
        "zh_TW": "120Hz 深度貼合 3D 空間游標（自動對齊物體表面深度，防雙游標）",
        "en": "120Hz Depth-Snapped 3D Spatial Cursor (Prevents Split 2D Cursor)",
        "ja": "120Hz 深度連動3D空間カーソル（二重カーソル防止・表面吸着）",
        "ko": "120Hz 깊이 밀착형 3D 공간 커서 (이중 커서 방지)",
        "zh_CN": "120Hz 深度贴合 3D 空间光标（自动对齐物体表面深度，防双光标）",
        "es": "Cursor Espacial 3D a 120Hz Ajustado a Profundidad (Evita Doble Cursor)",
        "de": "120Hz Tiefen-3D-Cursor (Verhindert doppelten Mauszeiger)",
    },
    "sw_capture_cursor": {
        "zh_TW": "同時擷取系統游標圖形（雙螢幕延伸模式選用）",
        "en": "Include OS Cursor in Capture (Optional for Dual-Screen)",
        "ja": "OSカーソルをキャプチャに含める（デュアル画面向け）",
        "ko": "OS 커서 캡처 포함 (듀얼 모니터 선택 사항)",
        "zh_CN": "同时捕获系统光标图形（双屏幕扩展模式选用）",
        "es": "Capturar Cursor del Sistema (Opcional en Doble Pantalla)",
        "de": "System-Mauszeiger mitaufnehmen (Optional bei Dual-Monitor)",
    },
    "sw_click_through": {
        "zh_TW": "單螢幕穿透覆蓋 Click-Through（實驗性，預設關閉）",
        "en": "Single-Screen Click-Through Overlay (Experimental, Default OFF)",
        "ja": "単一画面クリックスルー重畳（実験的・既定オフ）",
        "ko": "단일 모니터 클릭 통과 오버레이 (실험적 기능, 기본 꺼짐)",
        "zh_CN": "单屏幕穿透覆盖 Click-Through（实验性，默认关闭）",
        "es": "Superposición Click-Through en 1 Pantalla (Experimental, Desactivado)",
        "de": "Einzelmonitor Click-Through-Overlay (Experimentell, Standard AUS)",
    },
    "sw_cursor_cloak": {
        "zh_TW": "穿透模式下自動隱藏 Windows 原生 2D 游標（含防當機自動還原保護）",
        "en": "Hide Native 2D OS Cursor in Click-Through Mode (Crash-Safe Watchdog)",
        "ja": "クリックスルー時に標準2Dカーソルを隠す（クラッシュ時自動復元保護付）",
        "ko": "클릭 통과 모드에서 기본 2D 커서 숨기기 (크래시 자동 복구 보호)",
        "zh_CN": "穿透模式下自动隐藏 Windows 原生 2D 光标（含防崩溃自动还原保护）",
        "es": "Ocultar Cursor 2D Nativo en Click-Through (Con Guardián Anti-Fallos)",
        "de": "Nativen 2D-Cursor im Click-Through-Modus ausblenden (Absturzsicher)",
    },

    # Tab 2: 3D Tuning
    "card_depth_ctrl": {
        "zh_TW": "Depth 景深控制（自動深度 ＋ 手動微調）",
        "en": "Depth Strength Control (Auto-Depth + Live Manual Tuning)",
        "ja": "Depth 深度コントロール（自動深度＋手動微調整）",
        "ko": "Depth 깊이 제어 (자동 깊이 + 수동 미세 조정)",
        "zh_CN": "Depth 景深控制（自动深度 ＋ 手动微调）",
        "es": "Control de Profundidad (Auto-Depth + Ajuste Manual)",
        "de": "Tiefenstärke-Steuerung (Auto-Tiefe + Manuelle Feinabstimmung)",
    },
    "sw_auto_depth": {
        "zh_TW": "啟用自動深度 (Auto-Depth：依場景立體跨度與畫面動態自動平衡)",
        "en": "Enable Auto-Depth (Dynamically adapts to scene depth & motion)",
        "ja": "自動深度 (Auto-Depth：シーンの奥行きと動きに応じて自動最適化)",
        "ko": "자동 깊이 활성화 (Auto-Depth: 장면 깊이 및 움직임에 맞춰 자동 조절)",
        "zh_CN": "启用自动深度 (Auto-Depth：依场景立体跨度与画面动态自动平衡)",
        "es": "Activar Auto-Profundidad (Se adapta a la geometría y movimiento)",
        "de": "Auto-Tiefe aktivieren (Passt sich dynamisch an Szene & Bewegung an)",
    },
    "sl_depth_strength": {
        "zh_TW": "Depth 深度強度",
        "en": "Depth Strength",
        "ja": "Depth 深度強度",
        "ko": "Depth 깊이 강도",
        "zh_CN": "Depth 深度强度",
        "es": "Intensidad de Profundidad",
        "de": "3D-Tiefenstärke",
    },
    "card_popout_ctrl": {
        "zh_TW": "Pop-out 出屏遠近與自動匯聚（Auto-Convergence）",
        "en": "Pop-Out Distance & Auto-Convergence",
        "ja": "Pop-out 飛び出し距離と自動輻輳（Auto-Convergence）",
        "ko": "Pop-out 돌출 거리 및 자동 수렴 (Auto-Convergence)",
        "zh_CN": "Pop-out 出屏远近与自动汇聚（Auto-Convergence）",
        "es": "Distancia Pop-Out y Auto-Convergencia",
        "de": "Pop-Out-Distanz & Auto-Konvergenz",
    },
    "sw_auto_conv": {
        "zh_TW": "啟用自動匯聚 (Auto-Convergence：自動追蹤視覺主體焦點平面)",
        "en": "Enable Auto-Convergence (Automatically tracks main subject plane)",
        "ja": "自動輻輳 (Auto-Convergence：注目被写体の焦点面を自動追従)",
        "ko": "자동 수렴 활성화 (Auto-Convergence: 주요 피사체 초점면 자동 추적)",
        "zh_CN": "启用自动汇聚 (Auto-Convergence：自动追踪视觉主体焦点平面)",
        "es": "Activar Auto-Convergencia (Sigue automáticamente el plano focal)",
        "de": "Auto-Konvergenz aktivieren (Folgt automatisch dem Hauptmotiv)",
    },
    "sl_popout_bias": {
        "zh_TW": "Pop-out 遠近 (-退入螢幕內 / +往前浮出)",
        "en": "Pop-Out Offset (-Recessed Inside / +Closer Pop-Out)",
        "ja": "Pop-out 距離 (-奥へ引っ込める / +手前へ飛び出す)",
        "ko": "Pop-out 거리 (-화면 안쪽 / +화면 밖 돌출)",
        "zh_CN": "Pop-out 远近 (-退入屏幕内 / +往前浮出)",
        "es": "Desplazamiento Pop-Out (-Hacia dentro / +Hacia fuera)",
        "de": "Pop-Out-Versatz (-Hinter den Bildschirm / +Hervortreten)",
    },
    "sl_max_popout": {
        "zh_TW": "最大出屏安全上限 (Comfort Cap)",
        "en": "Max Pop-Out Comfort Cap",
        "ja": "最大飛び出し安全上限 (Comfort Cap)",
        "ko": "최대 돌출 안전 상한 (Comfort Cap)",
        "zh_CN": "最大出屏安全上限 (Comfort Cap)",
        "es": "Límite Máximo de Confort Pop-Out",
        "de": "Maximales Pop-Out-Komfortlimit",
    },
    "card_comfort": {
        "zh_TW": "Windows 桌面文字清晰度與視覺舒適保護",
        "en": "Windows UI Text Clarity & Visual Comfort Guards",
        "ja": "Windows UI文字くっきり保護と視覚快適ガード",
        "ko": "Windows UI 텍스트 선명도 및 시각 편안함 보호",
        "zh_CN": "Windows 桌面文字清晰度与视觉舒适保护",
        "es": "Claridad de Texto Windows y Protección Visual",
        "de": "Windows-Textschärfe & Sehkomfort-Schutz",
    },
    "sw_ui_text_guard": {
        "zh_TW": "桌面 UI 文字防扭曲保護（讓瀏覽器、檔案總管與程式碼文字筆直清晰）",
        "en": "Desktop UI & Text Flatness Guard (Keeps browser/IDE text razor-sharp)",
        "ja": "デスクトップUI文字歪み防止（ブラウザやエクスプローラーの文字を鮮明に維持）",
        "ko": "데스크톱 UI 텍스트 왜곡 방지 (브라우저/탐색기 글자를 또렷하게 유지)",
        "zh_CN": "桌面 UI 文字防扭曲保护（让浏览器、资源管理器与代码文字笔直清晰）",
        "es": "Protección de Texto e Interfaz (Mantiene nítido el texto del navegador/IDE)",
        "de": "UI- & Text-Verzerrungsschutz (Hält Browser- und Desktop-Text gestochen scharf)",
    },
    "sw_edge_guard": {
        "zh_TW": "左右邊框衝突保護 (Window Violation Guard)",
        "en": "Left/Right Bezel Window-Violation Guard",
        "ja": "左右ベゼル境界衝突ガード (Window Violation Guard)",
        "ko": "좌우 베젤 경계 충돌 보호 (Window Violation Guard)",
        "zh_CN": "左右边框冲突保护 (Window Violation Guard)",
        "es": "Protección de Bordes Laterales (Window Violation Guard)",
        "de": "Seitenrand-Konfliktschutz (Window Violation Guard)",
    },
    "sw_subtitle_guard": {
        "zh_TW": "底部工作列／字幕／遊戲 HUD 平面鎖定",
        "en": "Bottom Taskbar, Subtitles & Game HUD Plane Lock",
        "ja": "下部タスクバー・字幕・ゲームHUD平面ロック",
        "ko": "하단 작업 표시줄 / 자막 / 게임 HUD 평면 고정",
        "zh_CN": "底部任务栏／字幕／游戏 HUD 平面锁定",
        "es": "Bloqueo Plano de Barra de Tareas, Subtítulos y HUD",
        "de": "Taskleisten-, Untertitel- & HUD-Ebenenfixierung",
    },
    "lbl_osd_mode": {
        "zh_TW": "頂部 3D 狀態列 (HUD)",
        "en": "Top 3D Status HUD",
        "ja": "上部 3D ステータスHUD",
        "ko": "상단 3D 상태 표시줄 (HUD)",
        "zh_CN": "顶部 3D 状态栏 (HUD)",
        "es": "Barra de Estado 3D (HUD)",
        "de": "3D-Statusleiste (HUD)",
    },
    "osd_toast": {
        "zh_TW": "自動隱藏 Toast",
        "en": "Auto-Hide Toast",
        "ja": "自動非表示 (Toast)",
        "ko": "자동 숨김 (Toast)",
        "zh_CN": "自动隐藏 Toast",
        "es": "Auto-Ocultar",
        "de": "Auto-Ausblenden",
    },
    "osd_always": {
        "zh_TW": "常駐顯示",
        "en": "Always On",
        "ja": "常時表示",
        "ko": "항상 표시",
        "zh_CN": "常驻显示",
        "es": "Siempre Visible",
        "de": "Immer sichtbar",
    },
    "osd_off": {
        "zh_TW": "完全關閉",
        "en": "Hidden",
        "ja": "非表示",
        "ko": "끄기",
        "zh_CN": "完全关闭",
        "es": "Oculto",
        "de": "Aus",
    },
    "btn_reset_3d": {
        "zh_TW": "重設為舒適預設值",
        "en": "Reset to Comfort Defaults",
        "ja": "快適デフォルトに戻す",
        "ko": "편안한 기본값으로 초기화",
        "zh_CN": "重置为舒适默认值",
        "es": "Restablecer Valores Óptimos",
        "de": "Auf Komfort-Standard zurücksetzen",
    },

    # Tab 3: Hotkeys
    "card_hotkeys": {
        "zh_TW": "全域熱鍵設定（點擊右側按鈕後直接按下組合鍵；ESC 絕不會離開 3D）",
        "en": "Global Hotkeys (Click any button and press keys; ESC never exits 3D)",
        "ja": "グローバルホットキー設定（ボタンを押してキー入力；ESCで3D終了しません）",
        "ko": "전역 단축키 설정 (버튼 클릭 후 키 조합 입력; ESC는 3D를 종료하지 않음)",
        "zh_CN": "全局热键设置（点击右侧按钮后直接按下组合键；ESC 绝不会退出 3D）",
        "es": "Atajos Globales (Haz clic y pulsa tu combinación; ESC nunca sale del 3D)",
        "de": "Globale Tastenkürzel (Klicken & Tastenkombination drücken; ESC beendet 3D nie)",
    },
    "hotkeys_desc": {
        "zh_TW": "全部 17 個動作皆可自由設定全域熱鍵（即使焦點在全螢幕遊戲或瀏覽器內也能即時生效）。錄製時按 ESC 可取消錄製。",
        "en": "All 17 actions support custom system-wide hotkeys that work inside fullscreen apps and games. Press ESC while recording to cancel.",
        "ja": "全17種類の操作すべてにシステム全体のホットキーを割り当て可能（フルスクリーン中も有効）。登録中にESCでキャンセル。",
        "ko": "17가지 모든 동작에 전체 화면 게임/앱에서도 작동하는 전역 단축키를 지정할 수 있습니다. 입력 중 ESC를 누르면 취소됩니다.",
        "zh_CN": "全部 17 个动作皆可自由设置全局热键（即使焦点在全屏游戏或浏览器内也能实时生效）。录制时按 ESC 可取消录制。",
        "es": "Las 17 acciones admiten atajos globales activos incluso en juegos a pantalla completa. Pulsa ESC durante la grabación para cancelar.",
        "de": "Alle 17 Aktionen unterstützen systemweite Hotkeys (auch in Vollbildspielen). Drücken Sie während der Aufnahme ESC zum Abbrechen.",
    },
    "hk_press_combo": {
        "zh_TW": "請按下組合鍵...",
        "en": "Press keys...",
        "ja": "キーを入力...",
        "ko": "키 조합 입력...",
        "zh_CN": "请按下组合键...",
        "es": "Pulsa teclas...",
        "de": "Tasten drücken...",
    },
    "btn_clear": {
        "zh_TW": "清除",
        "en": "Clear",
        "ja": "解除",
        "ko": "해제",
        "zh_CN": "清除",
        "es": "Borrar",
        "de": "Löschen",
    },
    "btn_reset_hotkeys": {
        "zh_TW": "全部恢復預設熱鍵 (開始／離開：Alt+G)",
        "en": "Restore Default Hotkeys (Start/Exit: Alt+G)",
        "ja": "すべてのホットキーを既定に戻す (開始/終了: Alt+G)",
        "ko": "기본 단축키로 모두 복원 (시작/종료: Alt+G)",
        "zh_CN": "全部恢复默认热键 (开始／退出：Alt+G)",
        "es": "Restaurar Atajos Predeterminados (Iniciar/Salir: Alt+G)",
        "de": "Standard-Hotkeys wiederherstellen (Start/Ende: Alt+G)",
    },

    # Hotkey Action Labels (17 actions)
    "act_toggle_live": {
        "zh_TW": "開始 / 離開 Live 3D (全域常駐)",
        "en": "Start / Exit Live 3D (Global Toggle)",
        "ja": "Live 3D 開始 / 終了 (グローバル切替)",
        "ko": "Live 3D 시작 / 종료 (전역 토글)",
        "zh_CN": "开始 / 退出 Live 3D (全局常驻)",
        "es": "Iniciar / Salir de Live 3D (Global)",
        "de": "Live 3D Starten / Beenden (Global)",
    },
    "act_cycle_profile": {
        "zh_TW": "切換 3D 場景模式 (桌面/劇院/遊戲)",
        "en": "Cycle 3D Scene Profile (Desktop/Cinema/Gaming)",
        "ja": "3Dシーンモード切替 (デスクトップ/映画/ゲーム)",
        "ko": "3D 장면 프로필 전환 (데스크톱/시네마/게임)",
        "zh_CN": "切换 3D 场景模式 (桌面/影院/游戏)",
        "es": "Cambiar Perfil 3D (Escritorio/Cine/Juegos)",
        "de": "3D-Szenenprofil wechseln (Desktop/Kino/Gaming)",
    },
    "act_depth_up": {
        "zh_TW": "增加 Depth 深度",
        "en": "Increase Depth Strength",
        "ja": "Depth 深度を強くする",
        "ko": "Depth 깊이 증가",
        "zh_CN": "增加 Depth 深度",
        "es": "Aumentar Profundidad",
        "de": "3D-Tiefe erhöhen",
    },
    "act_depth_down": {
        "zh_TW": "減少 Depth 深度",
        "en": "Decrease Depth Strength",
        "ja": "Depth 深度を弱くする",
        "ko": "Depth 깊이 감소",
        "zh_CN": "减少 Depth 深度",
        "es": "Reducir Profundidad",
        "de": "3D-Tiefe verringern",
    },
    "act_toggle_auto_depth": {
        "zh_TW": "切換自動深度 (Auto-Depth)",
        "en": "Toggle Auto-Depth",
        "ja": "自動深度 (Auto-Depth) ON/OFF",
        "ko": "자동 깊이 (Auto-Depth) 전환",
        "zh_CN": "切换自动深度 (Auto-Depth)",
        "es": "Alternar Auto-Profundidad",
        "de": "Auto-Tiefe umschalten",
    },
    "act_pop_out_closer": {
        "zh_TW": "Pop-out 往前浮出 (更近)",
        "en": "Pop-Out Closer (Toward Viewer)",
        "ja": "Pop-out 手前へ飛び出す",
        "ko": "Pop-out 앞으로 돌출 (가깝게)",
        "zh_CN": "Pop-out 往前浮出 (更近)",
        "es": "Acercar Pop-Out (Hacia fuera)",
        "de": "Pop-Out näher heranholen",
    },
    "act_pop_out_farther": {
        "zh_TW": "Pop-out 往內退遠 (更深)",
        "en": "Pop-Out Deeper (Into Screen)",
        "ja": "Pop-out 奥へ引っ込める",
        "ko": "Pop-out 안쪽으로 후퇴 (깊게)",
        "zh_CN": "Pop-out 往内退远 (更深)",
        "es": "Alejar Pop-Out (Hacia dentro)",
        "de": "Pop-Out tiefer in den Bildschirm",
    },
    "act_max_pop_up": {
        "zh_TW": "提高最大出屏上限",
        "en": "Raise Max Pop-Out Cap",
        "ja": "最大飛び出し上限を上げる",
        "ko": "최대 돌출 상한 높이기",
        "zh_CN": "提高最大出屏上限",
        "es": "Subir Límite Máximo Pop-Out",
        "de": "Max. Pop-Out-Limit erhöhen",
    },
    "act_max_pop_down": {
        "zh_TW": "降低最大出屏上限",
        "en": "Lower Max Pop-Out Cap",
        "ja": "最大飛び出し上限を下げる",
        "ko": "최대 돌출 상한 낮추기",
        "zh_CN": "降低最大出屏上限",
        "es": "Bajar Límite Máximo Pop-Out",
        "de": "Max. Pop-Out-Limit senken",
    },
    "act_toggle_auto_conv": {
        "zh_TW": "切換自動匯聚 (Auto-Conv)",
        "en": "Toggle Auto-Convergence",
        "ja": "自動輻輳 (Auto-Conv) ON/OFF",
        "ko": "자동 수렴 (Auto-Conv) 전환",
        "zh_CN": "切换自动汇聚 (Auto-Conv)",
        "es": "Alternar Auto-Convergencia",
        "de": "Auto-Konvergenz umschalten",
    },
    "act_toggle_ui_text_guard": {
        "zh_TW": "切換桌面 UI 文字防扭曲保護",
        "en": "Toggle Desktop UI Text Clarity Guard",
        "ja": "デスクトップUI文字歪み防止 ON/OFF",
        "ko": "데스크톱 UI 텍스트 왜곡 방지 전환",
        "zh_CN": "切换桌面 UI 文字防扭曲保护",
        "es": "Alternar Protección de Texto UI",
        "de": "UI-Text-Verzerrungsschutz umschalten",
    },
    "act_toggle_edge_guard": {
        "zh_TW": "切換左右邊框衝突保護",
        "en": "Toggle Bezel Window-Violation Guard",
        "ja": "左右ベゼル衝突ガード ON/OFF",
        "ko": "좌우 베젤 경계 보호 전환",
        "zh_CN": "切换左右边框冲突保护",
        "es": "Alternar Protección de Bordes",
        "de": "Seitenrand-Schutz umschalten",
    },
    "act_toggle_subtitle_guard": {
        "zh_TW": "切換字幕／工作列平面鎖定",
        "en": "Toggle Taskbar & Subtitle Plane Lock",
        "ja": "字幕・タスクバー平面ロック ON/OFF",
        "ko": "자막 / 작업 표시줄 평면 고정 전환",
        "zh_CN": "切换字幕／任务栏平面锁定",
        "es": "Alternar Bloqueo de Subtítulos/Barra",
        "de": "Taskleisten- & Untertitel-Schutz umschalten",
    },
    "act_toggle_cursor_cloak": {
        "zh_TW": "切換單螢幕原生 2D 游標隱藏",
        "en": "Toggle Native 2D OS Cursor Cloak",
        "ja": "標準2Dカーソル非表示切替",
        "ko": "기본 2D OS 커서 숨김 전환",
        "zh_CN": "切换单屏幕原生 2D 光标隐藏",
        "es": "Alternar Ocultación de Cursor 2D",
        "de": "Nativen 2D-Cursor ein-/ausblenden",
    },
    "act_toggle_debug_depth": {
        "zh_TW": "切換 NPU 深度熱力圖預覽",
        "en": "Toggle NPU Depth Heatmap View",
        "ja": "NPU深度ヒートマップ表示切替",
        "ko": "NPU 깊이 히트맵 미리보기 전환",
        "zh_CN": "切换 NPU 深度热力图预览",
        "es": "Alternar Mapa Térmico de Profundidad",
        "de": "NPU-Tiefenkarte umschalten",
    },
    "act_toggle_osd": {
        "zh_TW": "切換狀態列模式 (自動隱藏/常駐/關閉)",
        "en": "Cycle HUD Mode (Auto-Toast / Always / Off)",
        "ja": "ステータスHUD表示切替 (自動/常時/オフ)",
        "ko": "상태 HUD 모드 전환 (자동/항상/꺼짐)",
        "zh_CN": "切换状态栏模式 (自动隐藏/常驻/关闭)",
        "es": "Cambiar Modo HUD (Auto / Siempre / Off)",
        "de": "HUD-Modus wechseln (Auto / Immer / Aus)",
    },
    "act_reset_params": {
        "zh_TW": "重設所有 3D 參數",
        "en": "Reset All 3D Parameters",
        "ja": "3Dパラメータを初期値に戻す",
        "ko": "모든 3D 매개변수 초기화",
        "zh_CN": "重置所有 3D 参数",
        "es": "Restablecer Parámetros 3D",
        "de": "Alle 3D-Parameter zurücksetzen",
    },

    # Tab 4: System & Dual-Vendor NPU Engine
    "card_win_startup": {
        "zh_TW": "Windows 系統常駐與開機啟動",
        "en": "Windows Startup & System Tray Behavior",
        "ja": "Windows スタートアップとタスクトレイ常駐",
        "ko": "Windows 시작 프로그램 및 시스템 트레이 설정",
        "zh_CN": "Windows 系统常驻与开机启动",
        "es": "Inicio con Windows y Bandeja del Sistema",
        "de": "Windows-Autostart & Systemleisten-Verhalten",
    },
    "sw_start_with_windows": {
        "zh_TW": "隨 Windows 開機自動啟動 (HKCU Run，免管理員權限)",
        "en": "Start Automatically with Windows (No Admin Required)",
        "ja": "Windows 起動時に自動開始 (管理者権限不要)",
        "ko": "Windows 시작 시 자동 실행 (관리자 권한 불필요)",
        "zh_CN": "随 Windows 开机自动启动 (HKCU Run，无需管理员权限)",
        "es": "Iniciar Automáticamente con Windows (Sin permisos de admin)",
        "de": "Automatisch mit Windows starten (Keine Admin-Rechte nötig)",
    },
    "sw_start_minimized": {
        "zh_TW": "啟動時自動最小化至系統匣 (背景待命，按熱鍵即刻進入 3D)",
        "en": "Start Minimized to System Tray (Ready for Instant Hotkey)",
        "ja": "起動時にタスクトレイへ最小化 (ホットキーで即3D起動)",
        "ko": "시작 시 시스템 트레이로 최소화 (단축키로 즉시 3D 실행)",
        "zh_CN": "启动时自动最小化到系统托盘 (后台待命，按热键即刻进入 3D)",
        "es": "Iniciar Minimizado en la Bandeja (Listo para atajo global)",
        "de": "Minimiert in der Systemleiste starten (Sofort per Hotkey bereit)",
    },
    "sw_close_to_tray": {
        "zh_TW": "關閉視窗時縮小至系統匣 (可由系統匣右鍵完整退出)",
        "en": "Close Window to System Tray (Quit anytime from Tray menu)",
        "ja": "閉じるボタンでタスクトレイに格納 (右クリックで完全終了)",
        "ko": "창 닫기 시 시스템 트레이로 축소 (트레이 우클릭으로 종료)",
        "zh_CN": "关闭窗口时缩小到系统托盘 (可由托盘右键完整退出)",
        "es": "Cerrar Ventana a la Bandeja del Sistema",
        "de": "Beim Schließen in Systemleiste minimieren",
    },
    "card_npu_engine": {
        "zh_TW": "雙平台純 NPU 推論引擎（支援 AMD Ryzen AI XDNA ＆ Intel Core Ultra NPU）",
        "en": "Universal Pure-NPU Engine (AMD Ryzen AI XDNA & Intel Core Ultra NPU)",
        "ja": "ユニバーサル純NPUエンジン（AMD Ryzen AI XDNA ＆ Intel Core Ultra NPU対応）",
        "ko": "통합 순수 NPU 엔진 (AMD Ryzen AI XDNA & Intel Core Ultra NPU 지원)",
        "zh_CN": "双平台纯 NPU 推理引擎（支持 AMD Ryzen AI XDNA ＆ Intel Core Ultra NPU）",
        "es": "Motor Universal 100% NPU (AMD Ryzen AI XDNA e Intel Core Ultra NPU)",
        "de": "Universelle Pure-NPU-Engine (AMD Ryzen AI XDNA & Intel Core Ultra NPU)",
    },
    "lbl_backend": {
        "zh_TW": "NPU 硬體後端",
        "en": "NPU Backend",
        "ja": "NPUバックエンド",
        "ko": "NPU 백엔드",
        "zh_CN": "NPU 硬件后端",
        "es": "Motor NPU",
        "de": "NPU-Backend",
    },
    "backend_auto_npu": {
        "zh_TW": "自動偵測 NPU (AMD/Intel)",
        "en": "Auto NPU (AMD / Intel)",
        "ja": "NPU自動検出 (AMD/Intel)",
        "ko": "NPU 자동 감지 (AMD/Intel)",
        "zh_CN": "自动检测 NPU (AMD/Intel)",
        "es": "Auto NPU (AMD / Intel)",
        "de": "Auto-NPU (AMD / Intel)",
    },
    "backend_amd_npu": {
        "zh_TW": "AMD XDNA NPU",
        "en": "AMD XDNA NPU",
        "ja": "AMD XDNA NPU",
        "ko": "AMD XDNA NPU",
        "zh_CN": "AMD XDNA NPU",
        "es": "AMD XDNA NPU",
        "de": "AMD XDNA NPU",
    },
    "backend_intel_npu": {
        "zh_TW": "Intel AI Boost NPU",
        "en": "Intel AI Boost NPU",
        "ja": "Intel AI Boost NPU",
        "ko": "Intel AI Boost NPU",
        "zh_CN": "Intel AI Boost NPU",
        "es": "Intel AI Boost NPU",
        "de": "Intel AI Boost NPU",
    },
    "backend_cpu": {
        "zh_TW": "CPU 測試",
        "en": "CPU Fallback",
        "ja": "CPU (テスト)",
        "ko": "CPU (테스트)",
        "zh_CN": "CPU 测试",
        "es": "CPU (Prueba)",
        "de": "CPU (Test)",
    },
    "lbl_quality_preset": {
        "zh_TW": "NPU 畫質檔位",
        "en": "NPU Resolution",
        "ja": "NPU画質モード",
        "ko": "NPU 화질 프리셋",
        "zh_CN": "NPU 画质档位",
        "es": "Calidad NPU",
        "de": "NPU-Auflösung",
    },
    "quality_desktop_hd": {
        "zh_TW": "桌面極致銳利 4K (原生 4K 合成 ＋ 高精細 224×392 NPU 深度)",
        "en": "Desktop Ultra-Sharp 4K (Native 4K + Fine 224×392 NPU Depth)",
        "ja": "デスクトップ超高精細 4K (ネイティブ4K ＋ 高精細 224×392 NPU深度)",
        "ko": "데스크톱 초고화질 4K (네이티브 4K + 고정밀 224×392 NPU 깊이)",
        "zh_CN": "桌面极致锐利 4K (原生 4K 合成 ＋ 高精细 224×392 NPU 深度)",
        "es": "Escritorio Ultra-Nítido 4K (4K Nativo + Profundidad NPU 224×392)",
        "de": "Desktop Ultra-Scharf 4K (Natives 4K + Feine 224×392 NPU-Tiefe)",
    },
    "quality_zimo": {
        "zh_TW": "ZIMO M1 原生 4K 60fps (1920×2160/眼 ＋ 高速 168×294 INT8 NPU)",
        "en": "ZIMO M1 Native 4K 60fps (1920×2160/eye + Fast 168×294 INT8 NPU)",
        "ja": "ZIMO M1 ネイティブ4K 60fps (1920×2160/片目 ＋ 高速 168×294 NPU)",
        "ko": "ZIMO M1 네이티브 4K 60fps (1920×2160/눈 + 고속 168×294 NPU)",
        "zh_CN": "ZIMO M1 原生 4K 60fps (1920×2160/眼 ＋ 高速 168×294 INT8 NPU)",
        "es": "ZIMO M1 4K Nativo 60fps (1920×2160/ojo + NPU Rápida 168×294)",
        "de": "ZIMO M1 Natives 4K 60fps (1920×2160/Auge + Schnelle 168×294 NPU)",
    },
    "quality_aura": {
        "zh_TW": "XREAL Aura 原生 Full-SBS 60fps (1920×1200/眼 ＋ 高速 NPU)",
        "en": "XREAL Aura Native Full-SBS 60fps (1920×1200/eye + Fast NPU)",
        "ja": "XREAL Aura ネイティブ Full-SBS 60fps (1920×1200/片目 ＋ 高速NPU)",
        "ko": "XREAL Aura 네이티브 Full-SBS 60fps (1920×1200/눈 + 고속 NPU)",
        "zh_CN": "XREAL Aura 原生 Full-SBS 60fps (1920×1200/眼 ＋ 高速 NPU)",
        "es": "XREAL Aura Full-SBS Nativo 60fps (1920×1200/ojo + NPU Rápida)",
        "de": "XREAL Aura Natives Full-SBS 60fps (1920×1200/Auge + Schnelle NPU)",
    },
    "quality_fast": {
        "zh_TW": "極速省電 FHD 60fps (960×1080/眼 ＋ 高速 168×294 NPU)",
        "en": "Ultra-Fast Eco FHD 60fps (960×1080/eye + Fast 168×294 NPU)",
        "ja": "超高速・省電力 FHD 60fps (960×1080/片目 ＋ 高速 168×294 NPU)",
        "ko": "초고속 저전력 FHD 60fps (960×1080/눈 + 고속 168×294 NPU)",
        "zh_CN": "极速省电 FHD 60fps (960×1080/眼 ＋ 高速 168×294 NPU)",
        "es": "Ultra-Rápido Eco FHD 60fps (960×1080/ojo + NPU 168×294)",
        "de": "Ultra-Schnell Eco FHD 60fps (960×1080/Auge + 168×294 NPU)",
    },
    "sw_depth_stride": {
        "zh_TW": "隔幀深度加速（Depth 30fps ＋ NPU 立體合成 60fps，推薦 Intel NPU 或高解析模式開啟）",
        "en": "Frame-Stride Boost (Depth @ 30fps + Stereo Synth @ 60fps, great for HD / Intel NPU)",
        "ja": "フレーム補間高速化（深度30fps＋立体合成60fps、HDモードやIntel NPUに最適）",
        "ko": "프레임 스트라이드 가속 (깊이 30fps + 입체 합성 60fps, HD 및 Intel NPU 권장)",
        "zh_CN": "隔帧深度加速（Depth 30fps ＋ NPU 立体合成 60fps，推荐 Intel NPU 或高分模式开启）",
        "es": "Aceleración Intercalada (Profundidad 30fps + Síntesis 60fps, ideal en HD/Intel NPU)",
        "de": "Frame-Stride-Boost (Tiefe 30fps + 3D-Synthese 60fps, ideal für HD / Intel NPU)",
    },
    "lbl_depth_model": {
        "zh_TW": "深度模型",
        "en": "Depth ONNX",
        "ja": "深度モデル",
        "ko": "깊이 모델",
        "zh_CN": "深度模型",
        "es": "Modelo Depth",
        "de": "Tiefenmodell",
    },
    "lbl_stereo_model": {
        "zh_TW": "立體合成",
        "en": "Stereo ONNX",
        "ja": "立体合成",
        "ko": "입체 합성",
        "zh_CN": "立体合成",
        "es": "Modelo Stereo",
        "de": "3D-Synthese",
    },
    "model_missing": {
        "zh_TW": "找不到檔案",
        "en": "Missing",
        "ja": "未検出",
        "ko": "파일 없음",
        "zh_CN": "未找到文件",
        "es": "No encontrado",
        "de": "Fehlt",
    },
    "model_precompiled": {
        "zh_TW": "NPU 快取就緒 (秒開)",
        "en": "NPU Cached (Instant)",
        "ja": "NPUキャッシュ済 (即時起動)",
        "ko": "NPU 캐시 완료 (즉시 실행)",
        "zh_CN": "NPU 缓存就绪 (秒开)",
        "es": "Caché NPU Lista",
        "de": "NPU-Cache bereit",
    },
    "model_ready": {
        "zh_TW": "內建 ONNX 就緒",
        "en": "Bundled ONNX Ready",
        "ja": "内蔵ONNX準備完了",
        "ko": "내장 ONNX 준비됨",
        "zh_CN": "内置 ONNX 就绪",
        "es": "ONNX Integrado Listo",
        "de": "ONNX-Modell bereit",
    },
    "card_npu_diag": {
        "zh_TW": "NPU 硬體即時診斷（AMD XDNA 2 ＆ Intel AI Boost）",
        "en": "Live NPU Hardware Diagnostics (AMD XDNA 2 & Intel AI Boost)",
        "ja": "NPU ハードウェア診断（AMD XDNA 2 ＆ Intel AI Boost）",
        "ko": "NPU 하드웨어 실시간 진단 (AMD XDNA 2 & Intel AI Boost)",
        "zh_CN": "NPU 硬件实时诊断（AMD XDNA 2 ＆ Intel AI Boost）",
        "es": "Diagnóstico de Hardware NPU (AMD XDNA 2 e Intel AI Boost)",
        "de": "NPU-Hardware-Diagnose (AMD XDNA 2 & Intel AI Boost)",
    },
    "btn_refresh_diag": {
        "zh_TW": "重新檢測 NPU 硬體",
        "en": "Re-Scan NPU Hardware",
        "ja": "NPUを再スキャン",
        "ko": "NPU 하드웨어 다시 검색",
        "zh_CN": "重新检测 NPU 硬件",
        "es": "Analizar Hardware NPU",
        "de": "NPU-Hardware neu prüfen",
    },
    "btn_enable_winml": {
        "zh_TW": "一鍵啟用／修復 Windows NPU 執行元件",
        "en": "One-Click Enable Windows NPU Runtime",
        "ja": "Windows NPUランタイムをワンクリック有効化",
        "ko": "원클릭 Windows NPU 런타임 활성화",
        "zh_CN": "一键启用／修复 Windows NPU 运行组件",
        "es": "Activar Runtime NPU de Windows en 1 Clic",
        "de": "Windows NPU-Laufzeit mit 1 Klick aktivieren",
    },
    "btn_open_data_dir": {
        "zh_TW": "開啟設定與 NPU 快取資料夾",
        "en": "Open Settings & NPU Cache Folder",
        "ja": "設定とNPUキャッシュフォルダを開く",
        "ko": "설정 및 NPU 캐시 폴더 열기",
        "zh_CN": "打开设置与 NPU 缓存文件夹",
        "es": "Abrir Carpeta de Datos y Caché NPU",
        "de": "Einstellungs- & NPU-Cache-Ordner öffnen",
    },
    "diag_scanning": {
        "zh_TW": "正在檢測 AMD / Intel NPU 硬體與驅動狀態...",
        "en": "Scanning AMD / Intel NPU hardware and drivers...",
        "ja": "AMD / Intel NPU ハードウェアとドライバーを診断中...",
        "ko": "AMD / Intel NPU 하드웨어 및 드라이버 상태 확인 중...",
        "zh_CN": "正在检测 AMD / Intel NPU 硬件与驱动状态...",
        "es": "Analizando hardware y controladores NPU AMD / Intel...",
        "de": "AMD / Intel NPU-Hardware und Treiber werden geprüft...",
    },
    "btn_warmup_benchmark": {
        "zh_TW": "⚡ 一鍵預編譯快取 ＆ NPU 效能測速",
        "en": "⚡ 1-Click Cache Warmup & NPU Benchmark",
        "ja": "⚡ キャッシュ事前コンパイル＆NPU速度測定",
        "ko": "⚡ 원클릭 캐시 컴파일 및 NPU 벤치마크",
        "zh_CN": "⚡ 一键预编译缓存 ＆ NPU 性能测速",
        "es": "⚡ Precompilar Caché y Benchmark NPU",
        "de": "⚡ 1-Klick Cache-Aufwärmen & NPU-Benchmark",
    },
    "bench_running": {
        "zh_TW": "⚡ 正在編譯模型至 NPU 並執行 0% GPU 基準測試（首次約需 15–90 秒）...",
        "en": "⚡ Compiling models onto NPU & running 0%-GPU benchmark (first time ~15-90s)...",
        "ja": "⚡ NPUへモデルをコンパイルし、0% GPUベンチマークを実行中（初回15〜90秒）...",
        "ko": "⚡ NPU에 모델을 컴파일하고 0% GPU 벤치마크 실행 중 (최초 약 15~90초)...",
        "zh_CN": "⚡ 正在编译模型至 NPU 并执行 0% GPU 基准测试（首次约需 15–90 秒）...",
        "es": "⚡ Compilando modelos en NPU y ejecutando prueba 0% GPU (15-90 s la 1ª vez)...",
        "de": "⚡ Modelle werden für NPU kompiliert & 0%-GPU-Benchmark läuft (ca. 15–90 Sek.)...",
    },
    "bench_result": {
        "zh_TW": "✅ {provider} 快取完成！NPU Depth: {d_ms:.1f} ms | 4K 立體合成: {s_ms:.1f} ms | 畫面延遲: {tot_ms:.1f} ms (非同步 ~{fps:.0f} FPS, 0% GPU)",
        "en": "✅ {provider} Ready! NPU Depth: {d_ms:.1f} ms | 4K Stereo: {s_ms:.1f} ms | Frame Latency: {tot_ms:.1f} ms (Async ~{fps:.0f} FPS, 0% GPU)",
        "ja": "✅ {provider} 完了！NPU Depth: {d_ms:.1f} ms | 4K立体合成: {s_ms:.1f} ms | 映像遅延: {tot_ms:.1f} ms (非同期 ~{fps:.0f} FPS, 0% GPU)",
        "ko": "✅ {provider} 준비 완료! NPU Depth: {d_ms:.1f} ms | 4K 입체 합성: {s_ms:.1f} ms | 프레임 지연: {tot_ms:.1f} ms (비동기 ~{fps:.0f} FPS, 0% GPU)",
        "zh_CN": "✅ {provider} 缓存完成！NPU Depth: {d_ms:.1f} ms | 4K 立体合成: {s_ms:.1f} ms | 画面延迟: {tot_ms:.1f} ms (异步 ~{fps:.0f} FPS, 0% GPU)",
        "es": "✅ ¡{provider} Listo! NPU Depth: {d_ms:.1f} ms | Estéreo 4K: {s_ms:.1f} ms | Latencia: {tot_ms:.1f} ms (Asíncrono ~{fps:.0f} FPS, 0% GPU)",
        "de": "✅ {provider} Bereit! NPU Depth: {d_ms:.1f} ms | 4K-Stereo: {s_ms:.1f} ms | Bildlatenz: {tot_ms:.1f} ms (Asynchron ~{fps:.0f} FPS, 0% GPU)",
    },
    "diag_note_amd_ready": {
        "zh_TW": "✅ AMD Ryzen AI NPU 已就緒！2D→3D 深度與多平面立體合成將 100% 由 AMD XDNA NPU 執行（0% GPU）。",
        "en": "✅ AMD Ryzen AI NPU is Ready! Both Depth and 13-plane Stereo MPI run 100% on AMD XDNA NPU (0% GPU).",
        "ja": "✅ AMD Ryzen AI NPU 準備完了！深度推定と立体合成の両方が100% AMD XDNA NPUで動作します（0% GPU）。",
        "ko": "✅ AMD Ryzen AI NPU 준비 완료! 깊이 추정과 입체 합성이 100% AMD XDNA NPU에서 실행됩니다 (0% GPU).",
        "zh_CN": "✅ AMD Ryzen AI NPU 已就绪！2D→3D 深度与多平面立体合成将 100% 由 AMD XDNA NPU 执行（0% GPU）。",
        "es": "✅ ¡NPU AMD Ryzen AI Lista! Profundidad y Síntesis 3D se ejecutan 100% en NPU AMD XDNA (0% GPU).",
        "de": "✅ AMD Ryzen AI NPU ist bereit! Tiefe & 3D-Synthese laufen zu 100% auf der AMD XDNA NPU (0% GPU).",
    },
    "diag_note_intel_ready": {
        "zh_TW": "✅ Intel AI Boost NPU 已就緒！2D→3D 深度與多平面立體合成將 100% 由 Intel NPU 執行（0% GPU）。",
        "en": "✅ Intel AI Boost NPU is Ready! Both Depth and 13-plane Stereo MPI run 100% on Intel NPU (0% GPU).",
        "ja": "✅ Intel AI Boost NPU 準備完了！深度推定と立体合成の両方が100% Intel NPUで動作します（0% GPU）。",
        "ko": "✅ Intel AI Boost NPU 준비 완료! 깊이 추정과 입체 합성이 100% Intel NPU에서 실행됩니다 (0% GPU).",
        "zh_CN": "✅ Intel AI Boost NPU 已就绪！2D→3D 深度与多平面立体合成将 100% 由 Intel NPU 执行（0% GPU）。",
        "es": "✅ ¡NPU Intel AI Boost Lista! Profundidad y Síntesis 3D se ejecutan 100% en NPU Intel (0% GPU).",
        "de": "✅ Intel AI Boost NPU ist bereit! Tiefe & 3D-Synthese laufen zu 100% auf der Intel NPU (0% GPU).",
    },
    "diag_note_need_runtime": {
        "zh_TW": "⚠️ 已偵測到 NPU 硬體，但執行元件尚未啟用。請確認已安裝最新 NPU 驅動，或點擊「一鍵啟用 Windows NPU 執行元件」。",
        "en": "⚠️ NPU hardware detected, but runtime provider is not active yet. Update NPU driver or click 'One-Click Enable Windows NPU Runtime'.",
        "ja": "⚠️ NPUハードウェアを検出しましたがランタイムが未有効です。最新NPUドライバーを確認するか下のボタンをクリックしてください。",
        "ko": "⚠️ NPU 하드웨어가 감지되었으나 런타임이 아직 활성화되지 않았습니다. 최신 NPU 드라이버를 확인하거나 아래 버튼을 클릭하세요.",
        "zh_CN": "⚠️ 已检测到 NPU 硬件，但运行组件尚未启用。请确认已安装最新 NPU 驱动，或点击“一键启用 Windows NPU 运行组件”。",
        "es": "⚠️ Hardware NPU detectado, pero el runtime aún no está activo. Actualiza el driver NPU o pulsa el botón inferior.",
        "de": "⚠️ NPU-Hardware erkannt, aber Laufzeit noch nicht aktiv. NPU-Treiber prüfen oder unten mit 1 Klick aktivieren.",
    },
    "diag_note_no_npu": {
        "zh_TW": "ℹ️ 未偵測到 AMD 或 Intel NPU 硬體，系統可自動使用 CPU 模式進行測試預覽。",
        "en": "ℹ️ No AMD or Intel NPU detected on this machine; CPU fallback mode is available for testing.",
        "ja": "ℹ️ AMD / Intel NPU が検出されませんでした。テスト用に CPU モードを利用できます。",
        "ko": "ℹ️ AMD 또는 Intel NPU가 감지되지 않았습니다. 테스트용으로 CPU 모드를 사용할 수 있습니다.",
        "zh_CN": "ℹ️ 未检测到 AMD 或 Intel NPU 硬件，系统可自动使用 CPU 模式进行测试预览。",
        "es": "ℹ️ No se detectó NPU AMD ni Intel; el modo CPU está disponible para pruebas.",
        "de": "ℹ️ Keine AMD- oder Intel-NPU erkannt; CPU-Modus steht zu Testzwecken bereit.",
    },

    # Tray & Dialogs
    "tray_start": {
        "zh_TW": "啟動 Live 3D ({hk})",
        "en": "Start Live 3D ({hk})",
        "ja": "Live 3D 開始 ({hk})",
        "ko": "Live 3D 시작 ({hk})",
        "zh_CN": "启动 Live 3D ({hk})",
        "es": "Iniciar Live 3D ({hk})",
        "de": "Live 3D starten ({hk})",
    },
    "tray_stop": {
        "zh_TW": "停止 Live 3D ({hk})",
        "en": "Stop Live 3D ({hk})",
        "ja": "Live 3D 停止 ({hk})",
        "ko": "Live 3D 중지 ({hk})",
        "zh_CN": "停止 Live 3D ({hk})",
        "es": "Detener Live 3D ({hk})",
        "de": "Live 3D stoppen ({hk})",
    },
    "tray_profiles": {
        "zh_TW": "3D 場景模式",
        "en": "3D Scene Profile",
        "ja": "3Dシーンモード",
        "ko": "3D 장면 프로필",
        "zh_CN": "3D 场景模式",
        "es": "Perfil de Escena 3D",
        "de": "3D-Szenenprofil",
    },
    "tray_open_ui": {
        "zh_TW": "開啟控制中心",
        "en": "Open Control Center",
        "ja": "設定画面を開く",
        "ko": "제어 센터 열기",
        "zh_CN": "打开控制中心",
        "es": "Abrir Panel de Control",
        "de": "Steuerzentrale öffnen",
    },
    "tray_quit": {
        "zh_TW": "結束程式",
        "en": "Quit Live 3D NPU",
        "ja": "終了",
        "ko": "종료",
        "zh_CN": "退出程序",
        "es": "Salir",
        "de": "Beenden",
    },
    "dlg_notice": {
        "zh_TW": "提醒",
        "en": "Notice",
        "ja": "お知らせ",
        "ko": "알림",
        "zh_CN": "提示",
        "es": "Aviso",
        "de": "Hinweis",
    },
    "dlg_error": {
        "zh_TW": "執行錯誤",
        "en": "Runtime Error",
        "ja": "実行エラー",
        "ko": "실행 오류",
        "zh_CN": "运行错误",
        "es": "Error de Ejecución",
        "de": "Laufzeitfehler",
    },
    "dlg_hk_keep_toggle": {
        "zh_TW": "「開始 / 離開 Live 3D」不可清空，請至少保留一組熱鍵（例如 Alt+G）。",
        "en": "'Start / Exit Live 3D' cannot be unbound. Please keep at least one hotkey (e.g. Alt+G).",
        "ja": "「Live 3D 開始 / 終了」は解除できません。最低1つのホットキー（例: Alt+G）を設定してください。",
        "ko": "'Live 3D 시작 / 종료' 단축키는 비울 수 없습니다. 최소 하나의 키(예: Alt+G)를 유지하세요.",
        "zh_CN": "“开始 / 退出 Live 3D”不可清空，请至少保留一组热键（例如 Alt+G）。",
        "es": "'Iniciar / Salir de Live 3D' no puede quedar vacío. Mantén al menos un atajo (ej. Alt+G).",
        "de": "'Live 3D Starten / Beenden' darf nicht leer sein. Bitte mindestens ein Kürzel behalten (z.B. Alt+G).",
    },
    "dlg_hk_conflict_title": {
        "zh_TW": "熱鍵衝突",
        "en": "Hotkey Conflict",
        "ja": "ホットキーの重複",
        "ko": "단축키 중복",
        "zh_CN": "热键冲突",
        "es": "Conflicto de Atajo",
        "de": "Tastenkürzel-Konflikt",
    },
    "dlg_hk_conflict_msg": {
        "zh_TW": "熱鍵 `{hk}` 目前已指派給「{other}」。\n要覆蓋並清除原動作的熱鍵嗎？",
        "en": "Hotkey `{hk}` is already assigned to '{other}'.\nReassign it here?",
        "ja": "ホットキー `{hk}` は既に「{other}」に割り当てられています。\n上書きしますか？",
        "ko": "`{hk}` 단축키는 이미 '{other}'에 할당되어 있습니다.\n덮어쓰시겠습니까?",
        "zh_CN": "热键 `{hk}` 目前已指派给“{other}”。\n要覆盖并清除原动作的热键吗？",
        "es": "El atajo `{hk}` ya está asignado a '{other}'.\n¿Deseas reasignarlo?",
        "de": "Das Kürzel `{hk}` ist bereits '{other}' zugewiesen.\nÜberschreiben?",
    },
    "dlg_missing_window": {
        "zh_TW": "請先選擇一個目標視窗，或切換為「全桌面空間 3D」模式！",
        "en": "Please select a target window first, or switch to 'Full Spatial Desktop' mode!",
        "ja": "対象ウィンドウを選択するか、「全画面空間デスクトップ」モードに切り替えてください。",
        "ko": "대상 창을 선택하거나 '전체 공간 데스크톱' 모드로 전환해 주세요!",
        "zh_CN": "请先选择一个目标窗口，或切换为“全桌面空间 3D”模式！",
        "es": "Selecciona una ventana de destino o cambia al modo 'Escritorio 3D Completo'.",
        "de": "Bitte wählen Sie ein Zielfenster oder wechseln Sie in den Modus 'Vollbild 3D-Desktop'!",
    },
    "dlg_startup_fail": {
        "zh_TW": "無法寫入 Windows 開機啟動登錄檔。",
        "en": "Could not update Windows Startup registry key.",
        "ja": "Windows スタートアップのレジストリ更新に失敗しました。",
        "ko": "Windows 시작 프로그램 레지스트리를 업데이트할 수 없습니다.",
        "zh_CN": "无法写入 Windows 开机启动注册表。",
        "es": "No se pudo actualizar el registro de inicio de Windows.",
        "de": "Windows-Autostart-Registrierung konnte nicht aktualisiert werden.",
    },
}


def tr(key: str, **kwargs) -> str:
    """Translate `key` into the active language with optional `.format(**kwargs)`."""
    entry = TRANSLATIONS.get(key)
    if not entry:
        text = key
    else:
        text = entry.get(_RESOLVED_LANG) or entry.get("en") or next(iter(entry.values()))
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text
