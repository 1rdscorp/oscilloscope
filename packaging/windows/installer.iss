; SPDX-License-Identifier: GPL-3.0-or-later
; Inno Setup 6 script.  Build with:
;   ISCC /DAppVersion=1.0.0 packaging\windows\installer.iss
; Expects the PyInstaller output in dist\ScopeStudio6022.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "Scope Studio 6022"
#define AppExe "ScopeStudio6022.exe"
#define Root "..\.."
; Where scope-driver.ps1 writes if it cannot write beside itself.
#define SpareDriverLog "{win}\Logs\ScopeStudio6022-driver-setup.log"

[Setup]
AppId={{8F0B5C52-6022-4C1E-9E3A-2C3F1B7D6022}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Scope Studio 6022 contributors
AppPublisherURL=https://github.com/1rdscorp/oscilloscope
AppSupportURL=https://github.com/1rdscorp/oscilloscope/issues
VersionInfoVersion={#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
LicenseFile={#Root}\LICENSE
OutputDir={#Root}\dist\out
OutputBaseFilename=ScopeStudio6022-{#AppVersion}-setup
SetupIconFile={#Root}\packaging\windows\scopestudio.ico
UninstallDisplayIcon={app}\{#AppExe}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; The driver step and Program Files both need elevation.
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Windows 10 1809 is the oldest version Qt 6 supports.
MinVersion=10.0.17763
ChangesAssociations=yes
AppMutex=ScopeStudio6022-running
CloseApplications=yes
SetupLogging=yes
RestartApplications=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "it"; MessagesFile: "compiler:Languages\Italian.isl"
Name: "nl"; MessagesFile: "compiler:Languages\Dutch.isl"
Name: "pl"; MessagesFile: "compiler:Languages\Polish.isl"
Name: "pt"; MessagesFile: "compiler:Languages\Portuguese.isl"

[Tasks]
Name: "driver"; Description: "Set up the USB driver (Microsoft WinUSB) for Hantek 6022BE/BL scopes"; GroupDescription: "USB driver:"
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "associate"; Description: "Open .s6022 session files with {#AppName}"; GroupDescription: "File types:"

[Files]
Source: "{#Root}\dist\ScopeStudio6022\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; Files of an older version must not be mixed with the new ones.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\licenses"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\{#AppName} (demo, no hardware)"; Filename: "{app}\{#AppExe}"; Parameters: "--demo"
Name: "{group}\User manual"; Filename: "{app}\docs\MANUAL.html"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.s6022"; ValueType: string; ValueData: "ScopeStudio6022.Session"; Flags: uninsdeletevalue; Tasks: associate
Root: HKA; Subkey: "Software\Classes\ScopeStudio6022.Session"; ValueType: string; ValueData: "Oscilloscope session"; Flags: uninsdeletekey; Tasks: associate
Root: HKA; Subkey: "Software\Classes\ScopeStudio6022.Session\DefaultIcon"; ValueType: string; ValueData: "{app}\{#AppExe},0"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\ScopeStudio6022.Session\shell\open\command"; ValueType: string; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: associate

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent runasoriginaluser

[UninstallRun]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File ""{app}\driver\scope-driver.ps1"" -Action Uninstall"; Flags: runhidden waituntilterminated logoutput; RunOnceId: "RemoveDriver"

[UninstallDelete]
Type: files; Name: "{app}\driver\driver-setup.log"
Type: files; Name: "{#SpareDriverLog}"

[Code]
var
  RestartForDriver: Boolean;

procedure InstallDriver;
var
  ResultCode: Integer;
  Started: Boolean;
  DriverLog: String;
begin
  WizardForm.StatusLabel.Caption := 'Installing the WinUSB driver ...';
  Started := Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' +
    ExpandConstant('{app}\driver\scope-driver.ps1') + '" -Action Install',
    '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Log(Format('Driver step: started=%d exit=%d', [Ord(Started), ResultCode]));
  DriverLog := ExpandConstant('{#SpareDriverLog}');
  if not FileExists(DriverLog) then
    DriverLog := ExpandConstant('{app}\driver\driver-setup.log');
  if Started and (ResultCode = 3010) then
    RestartForDriver := True
  else if (not Started) or (ResultCode <> 0) then
    SuppressibleMsgBox('The program is installed, but the USB driver could not be set up (code ' +
      IntToStr(ResultCode) + ').' + #13#10#13#10 +
      'Demo mode works without it. For real hardware, start the program and use ' +
      'Help > USB driver assistant.' + #13#10#13#10 +
      'Details: ' + DriverLog,
      mbInformation, MB_OK, IDOK);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('driver') then
    InstallDriver;
end;

function NeedRestart: Boolean;
begin
  Result := RestartForDriver;
end;

// Before the uninstaller deletes a shortcut, it asks the Windows shell to unpin it from the taskbar. Without a normal
// desktop, as on build servers and in software distribution, the shell can take most of a minute for each answer, and
// there nobody has pinned anything. A silent uninstall therefore deletes the shortcuts itself: for a shortcut that does
// not exist any more, the shell is not asked. The names are those of the section [Icons].
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usUninstall) and UninstallSilent then
  try
    DeleteFile(ExpandConstant('{group}\{#AppName}.lnk'));
    DeleteFile(ExpandConstant('{group}\{#AppName} (demo, no hardware).lnk'));
    DeleteFile(ExpandConstant('{group}\User manual.lnk'));
    DeleteFile(ExpandConstant('{group}\{cm:UninstallProgram,{#AppName}}.lnk'));
    DeleteFile(ExpandConstant('{autodesktop}\{#AppName}.lnk'));
  except
    Log('Shortcuts: ' + GetExceptionMessage);  // the uninstaller deletes them later
  end;
end;
