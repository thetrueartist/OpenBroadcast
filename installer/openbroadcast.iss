; Inno Setup script — built by .github/workflows/build-windows.yml
#define AppName "OpenBroadcast"
; PyInstaller 6 puts data files under _internal\
#define HaveVcam FileExists(AddBackslash(SourcePath) + "..\dist\OpenBroadcast\_internal\vcam\UnityCaptureFilter64.dll")
#ifndef AppVersion
  #define AppVersion "1.1.16"
#endif

[Setup]
AppId={{7E4B6E52-4C8F-4E0B-9A7C-0B7D4A9C2B11}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=OpenBroadcast contributors
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
OutputDir=..\dist
OutputBaseFilename=OpenBroadcast-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=openbroadcast.ico
UninstallDisplayIcon={app}\OpenBroadcast.exe
WizardStyle=modern
; Installing for the current user needs no administrator rights. Only the virtual camera (a
; DirectShow filter registered machine-wide) needs them: it is offered when installing for all users,
; and can be added later from Settings, which asks for elevation once.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional shortcuts:"
Name: "startup"; Description: "Launch {#AppName} when I sign in (keeps the virtual camera and mic ready)"; GroupDescription: "Startup:"; Flags: unchecked
#if HaveVcam
Name: "vcam"; Description: "Install the ""Camera ({#AppName})"" virtual camera"; GroupDescription: "Virtual devices:"; Check: IsAdminInstallMode
#endif

[Files]
Source: "..\dist\OpenBroadcast\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\OpenBroadcast.exe"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\OpenBroadcast.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "{#AppName}"; ValueData: """{app}\OpenBroadcast.exe"" --minimized"; Flags: uninsdeletevalue; Tasks: startup

[Run]
#if HaveVcam
Filename: "{sys}\regsvr32.exe"; Parameters: "/s ""/i:UnityCaptureName=Camera ({#AppName})"" ""{app}\_internal\vcam\UnityCaptureFilter64.dll"""; Tasks: vcam; Flags: runhidden
Filename: "{syswow64}\regsvr32.exe"; Parameters: "/s ""/i:UnityCaptureName=Camera ({#AppName})"" ""{app}\_internal\vcam\UnityCaptureFilter32.dll"""; Tasks: vcam; Flags: runhidden; Check: IsWin64
#endif
Filename: "{app}\OpenBroadcast.exe"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
#if HaveVcam
Filename: "{sys}\regsvr32.exe"; Parameters: "/s /u ""{app}\_internal\vcam\UnityCaptureFilter64.dll"""; Flags: runhidden; RunOnceId: "vcam64"; Check: IsAdminInstallMode
Filename: "{syswow64}\regsvr32.exe"; Parameters: "/s /u ""{app}\_internal\vcam\UnityCaptureFilter32.dll"""; Flags: runhidden; RunOnceId: "vcam32"; Check: IsWin64 and IsAdminInstallMode
#endif
