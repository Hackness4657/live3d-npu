; Inno Setup 6 Script — Multi-Language Single-EXE Consumer Windows Installer for Live 3D NPU v2.0
; Produces ONE self-contained installer: dist\installer\Live3D-NPU-Setup.exe (no UAC admin required!)

#define MyAppName "Live 3D NPU"
#define MyAppVersion "2.3.2"
#define MyAppPublisher "Hackness4657"
#define MyAppURL "https://github.com/Hackness4657/live3d-npu"
#define MyAppExeName "Live3D-NPU.exe"

[Setup]
AppId={{7E8C9E5A-3B44-4A27-9D1A-2B9E6D41A8F3}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion} (AMD XDNA & Intel AI Boost Pure NPU)
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppMutex=Local\Live3DAuraNPU_SingleInstanceMutex
CloseApplications=yes
DefaultDirName={localappdata}\Programs\Live3D-NPU
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist\installer
OutputBaseFilename=Live3D-NPU-Setup
SetupIconFile=..\assets\app.ico
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
WizardStyle=modern
ShowLanguageDialog=auto
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
#if FileExists(AddBackslash(SourcePath) + "languages\ChineseTraditional.isl")
Name: "chinesetraditional"; MessagesFile: "languages\ChineseTraditional.isl"
#elif FileExists(AddBackslash(CompilerPath) + "Languages\ChineseTraditional.isl")
Name: "chinesetraditional"; MessagesFile: "compiler:Languages\ChineseTraditional.isl"
#endif
#if FileExists(AddBackslash(SourcePath) + "languages\ChineseSimplified.isl")
Name: "chinesesimplified"; MessagesFile: "languages\ChineseSimplified.isl"
#elif FileExists(AddBackslash(CompilerPath) + "Languages\ChineseSimplified.isl")
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
#endif
#if FileExists(AddBackslash(CompilerPath) + "Languages\Japanese.isl")
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
#endif
#if FileExists(AddBackslash(SourcePath) + "languages\Korean.isl")
Name: "korean"; MessagesFile: "languages\Korean.isl"
#elif FileExists(AddBackslash(CompilerPath) + "Languages\Korean.isl")
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
#endif
#if FileExists(AddBackslash(CompilerPath) + "Languages\Spanish.isl")
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
#endif
#if FileExists(AddBackslash(CompilerPath) + "Languages\German.isl")
Name: "german"; MessagesFile: "compiler:Languages\German.isl"
#endif

[CustomMessages]
english.CreateDesktopShortcut=Create a &desktop shortcut
english.AutoStartTray=Start {#MyAppName} minimized in System Tray when Windows starts (press Alt+G anytime for 3D)
english.LaunchNow=Launch {#MyAppName} now
#if FileExists(AddBackslash(SourcePath) + "languages\ChineseTraditional.isl") || FileExists(AddBackslash(CompilerPath) + "Languages\ChineseTraditional.isl")
chinesetraditional.CreateDesktopShortcut=在桌面建立捷徑(&D)
chinesetraditional.AutoStartTray=隨 Windows 開機自動啟動並最小化至系統匣（隨時按 Alt+G 進入 3D）
chinesetraditional.LaunchNow=立即啟動 {#MyAppName}
#endif
#if FileExists(AddBackslash(SourcePath) + "languages\ChineseSimplified.isl") || FileExists(AddBackslash(CompilerPath) + "Languages\ChineseSimplified.isl")
chinesesimplified.CreateDesktopShortcut=创建桌面快捷方式(&D)
chinesesimplified.AutoStartTray=随 Windows 开机自动启动并最小化到系统托盘（随时按 Alt+G 进入 3D）
chinesesimplified.LaunchNow=立即启动 {#MyAppName}
#endif
#if FileExists(AddBackslash(CompilerPath) + "Languages\Japanese.isl")
japanese.CreateDesktopShortcut=デスクトップ上にショートカットを作成する(&D)
japanese.AutoStartTray=Windows 起動時にタスクトレイへ最小化して自動開始 (Alt+G で即座に 3D 起動)
japanese.LaunchNow={#MyAppName} を今すぐ起動する
#endif
#if FileExists(AddBackslash(SourcePath) + "languages\Korean.isl") || FileExists(AddBackslash(CompilerPath) + "Languages\Korean.isl")
korean.CreateDesktopShortcut=바탕 화면에 바로 가기 만들기(&D)
korean.AutoStartTray=Windows 시작 시 시스템 트레이로 자동 실행 (Alt+G 단축키로 즉시 3D 전환)
korean.LaunchNow={#MyAppName} 지금 실행
#endif
#if FileExists(AddBackslash(CompilerPath) + "Languages\Spanish.isl")
spanish.CreateDesktopShortcut=Crear un icono en el &escritorio
spanish.AutoStartTray=Iniciar {#MyAppName} minimizado en la bandeja al arrancar Windows (Alt+G para 3D)
spanish.LaunchNow=Ejecutar {#MyAppName} ahora
#endif
#if FileExists(AddBackslash(CompilerPath) + "Languages\German.isl")
german.CreateDesktopShortcut=&Desktop-Verknüpfung erstellen
german.AutoStartTray={#MyAppName} beim Windows-Start minimiert in der Systemleiste starten (Alt+G für 3D)
german.LaunchNow={#MyAppName} jetzt starten
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopShortcut}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "autostart"; Description: "{cm:AutoStartTray}"

[Files]
Source: "..\dist\Live3D-NPU\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "Live3DAuraNPU"; ValueData: """{app}\{#MyAppExeName}"" --minimized"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchNow}"; Flags: nowait postinstall skipifsilent
