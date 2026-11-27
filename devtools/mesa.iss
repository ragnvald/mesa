; Inno Setup script for the MESA Windows installer.
; Compiled by devtools\build_installer.py, which passes AppVersion, SourceDir, OutputDir and
; OutputName, and SignToolName when the installer is to be signed. Paths are relative to this file.

#ifndef AppVersion
  #error Compile this through devtools\build_installer.py
#endif
#ifndef Compression
  #define Compression "lzma2/max"
#endif
#ifndef Solid
  #define Solid "yes"
#endif

[Setup]
; AppId ties an upgrade to the installed program. Never change it.
AppId={{C7F0A38A-E000-4283-886F-9F137BEE8B28}
AppName=MESA
AppVersion={#AppVersion}
AppVerName=MESA {#AppVersion}
AppPublisher=Ragnvald Larsens Tjenester
AppPublisherURL=https://github.com/ragnvald/mesa
AppSupportURL=https://github.com/ragnvald/mesa/wiki
VersionInfoVersion={#AppVersion}
; Per user, no administrator rights: {autopf} is %LocalAppData%\Programs.
PrivilegesRequired=lowest
DefaultDirName={autopf}\MESA
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=..\LICENSE
SetupIconFile=..\system_resources\mesa.ico
UninstallDisplayIcon={app}\mesa.exe
UninstallDisplayName=MESA {#AppVersion}
WizardStyle=modern
Compression={#Compression}
SolidCompression={#Solid}
LZMAUseSeparateProcess=yes
OutputDir={#OutputDir}
OutputBaseFilename={#OutputName}
#ifdef SignToolName
SignTool={#SignToolName}
SignedUninstaller=yes
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; An upgrade must not run on libraries left behind by the version before it.
; Neither folder holds user data: a project lives in the workspace the user chose.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\tools"

[Files]
; The layout is kept as built: mesa.exe finds its helpers in {app}\tools.
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\MESA"; Filename: "{app}\mesa.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\MESA"; Filename: "{app}\mesa.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\mesa.exe"; Description: "{cm:LaunchProgram,MESA}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Only what the program itself may have left in its own two folders. The workspace is not touched.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\tools"
