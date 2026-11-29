; Inno Setup script for the MESA Windows installer.
; Compiled by devtools\build_installer.py, which passes AppVersion, SourceDir, OutputDir,
; OutputName and LicenseText, and SignToolName when the installer is to be signed. Paths are
; relative to this file.

#ifndef AppVersion
  #error Compile this through devtools\build_installer.py
#endif
#ifndef LicenseText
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
AppCopyright=Copyright (C) 2023-2026 Ragnvald Larsen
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
; The license is shown, not asked for (Next only): the GPL does not require anyone to accept
; it to run the program. Not LicenseFile, which always asks.
InfoBeforeFile={#LicenseText}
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

[Messages]
; The "information" page is the license page.
WizardInfoBefore=License
InfoBeforeLabel=MESA is free software. These are the terms it comes with.
InfoBeforeClickLabel=You do not need to accept the license to run MESA. Click Next to continue.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; An upgrade must not run on libraries left behind by the version before it.
; Neither folder holds user data: a project lives in the workspace the user chose.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\tools"

[Files]
; The layout is kept as built: mesa.exe finds its helpers in {app}\tools. LICENSE.txt and the
; licenses folder are part of it.
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\MESA"; Filename: "{app}\mesa.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\MESA"; Filename: "{app}\mesa.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\mesa.exe"; Description: "{cm:LaunchProgram,MESA}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Only what the program itself may have left in its own two folders. The workspace is not touched.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\tools"

[Code]
// Where the program goes and where the data is kept, said before anything is installed.
// Shown on upgrades too, when the folder page is not.
procedure InitializeWizard;
begin
  CreateOutputMsgMemoPage(wpInfoBefore, 'Program and data', 'MESA uses two separate folders.',
    'Where the program is installed, and where your data is kept:',
    'THE PROGRAM' + #13#10 +
    'Normally %LocalAppData%\Programs\MESA. Installed for your user account only, without ' +
    'administrator rights.' + #13#10 +
    'An upgrade replaces it. Uninstalling removes it. Do not keep your own files there.' + #13#10 + #13#10 +
    // No line may begin with "#": the preprocessor reads it as one of its directives.
    'YOUR DATA' + #13#10 +
    'You choose the folder the first time MESA starts. MESA proposes a folder called MESA in ' +
    'your Documents, or one outside OneDrive or a similar service if your Documents are ' +
    'synchronised.' + #13#10 +
    'It holds your input data, results, reports, settings and log.' + #13#10 +
    'Installing, upgrading and uninstalling leave it untouched. If you have a data folder from ' +
    'an earlier version, MESA asks whether to continue with it.');
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo,
  MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
begin
  Result := 'Program folder:' + NewLine + Space + ExpandConstant('{app}') + NewLine + NewLine +
    'Your data:' + NewLine +
    Space + 'A separate folder, chosen when MESA first starts.' + NewLine +
    Space + 'An existing data folder is kept as it is.';
  if MemoTasksInfo <> '' then
    Result := Result + NewLine + NewLine + MemoTasksInfo;
end;
