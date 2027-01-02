; Korat's Windows installer (NSIS 3, Unicode), built by scripts/release-app.sh:
;
;   makensis -DVERSION=<x.y.z> -DSRC=<folder with korat.exe, korat.ico, LICENSE, LICENSE-SERVICE and the notices> -DOUT=<setup.exe> korat-installer.nsi
;
; Per user: installs to %LOCALAPPDATA%\Programs\Korat without administrator rights, adds a Start menu shortcut (and a
; desktop one unless unticked) and an entry in Settings > Apps. Uninstalling removes the program and leaves the user's
; data alone: the app's folder (%APPDATA%\Korat) and the backend home (%USERPROFILE%\.korat) with its instances.
; Not signed: there is no Windows code-signing certificate, so SmartScreen asks once for the downloaded installer.
;
; The app updates itself with it (app/src/update.rs): it leaves and runs the newer installer as
;
;   Korat-<v>-windows-x86_64-setup.exe /S /RELAUNCH [/D=<the folder the app is in>]
;
; Silent (/S), the installer shows nothing: it waits up to a minute for korat.exe to close, installs, and with
; /RELAUNCH opens the app again.

!ifndef VERSION
  !error "-DVERSION=<x.y.z> is required"
!endif
!ifndef SRC
  !error "-DSRC=<folder> is required"
!endif
!ifndef OUT
  !define OUT "Korat-${VERSION}-windows-x86_64-setup.exe"
!endif

Unicode true
ManifestDPIAware true
SetCompressor /SOLID lzma
RequestExecutionLevel user

!include MUI2.nsh
!include LogicLib.nsh
!include FileFunc.nsh
!include WinVer.nsh

!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Korat"

Name "Korat"
OutFile "${OUT}"
InstallDir "$LOCALAPPDATA\Programs\Korat"
InstallDirRegKey HKCU "Software\Korat" "InstallDir"
BrandingText "Korat ${VERSION}"

; (the installer's and the uninstaller's own icon; the shortcuts show korat.exe's, which is the same picture)
!define MUI_ICON "${SRC}/korat.ico"
!define MUI_UNICON "${SRC}/korat.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\korat.exe"
; (the finish page's second box makes the desktop shortcut)
!define MUI_FINISHPAGE_SHOWREADME ""
!define MUI_FINISHPAGE_SHOWREADME_TEXT "$(DesktopShortcut)"
!define MUI_FINISHPAGE_SHOWREADME_FUNCTION DesktopShortcut

!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

; (the first is the fallback; Windows' display language picks among them)
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "SimpChinese"
!insertmacro MUI_LANGUAGE "TradChinese"

LangString DesktopShortcut ${LANG_ENGLISH} "Create a desktop shortcut"
LangString DesktopShortcut ${LANG_SIMPCHINESE} "创建桌面快捷方式"
LangString DesktopShortcut ${LANG_TRADCHINESE} "建立桌面捷徑"
LangString Running ${LANG_ENGLISH} "Korat is running. Close it, then click Retry."
LangString Running ${LANG_SIMPCHINESE} "Korat 正在运行。请先关掉它，再点“重试”。"
LangString Running ${LANG_TRADCHINESE} "Korat 正在執行。請先關閉它，再按「重試」。"
LangString OldWindows ${LANG_ENGLISH} "Korat needs Windows 10 or later."
LangString OldWindows ${LANG_SIMPCHINESE} "Korat 需要 Windows 10 或更新的版本。"
LangString OldWindows ${LANG_TRADCHINESE} "Korat 需要 Windows 10 或更新版本。"

VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=${LANG_ENGLISH} "ProductName" "Korat"
VIAddVersionKey /LANG=${LANG_ENGLISH} "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "FileDescription" "Korat ${VERSION} Setup"
VIAddVersionKey /LANG=${LANG_ENGLISH} "LegalCopyright" "GPL-3.0-or-later"

Var Relaunch
Var Waited

; A running program cannot be overwritten or deleted: wait until korat.exe opens for writing. With a window, the user
; is asked to close the app; silent (the app updating itself: it is on its way out), half a second at a time, a minute
; at most.
!macro WaitClosed
  StrCpy $Waited 0
  ${Do}
    ${IfNot} ${FileExists} "$INSTDIR\korat.exe"
      ${Break}
    ${EndIf}
    ClearErrors
    FileOpen $0 "$INSTDIR\korat.exe" a
    ${IfNot} ${Errors}
      FileClose $0
      ${Break}
    ${EndIf}
    ${If} ${Silent}
      IntOp $Waited $Waited + 1
      ${If} $Waited > 120
        SetErrorLevel 2
        Abort
      ${EndIf}
      Sleep 500
    ${Else}
      MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "$(Running)" IDRETRY +2
      Abort
    ${EndIf}
  ${Loop}
!macroend

Function .onInit
  ${IfNot} ${AtLeastWin10}
    MessageBox MB_OK|MB_ICONSTOP "$(OldWindows)" /SD IDOK
    Abort
  ${EndIf}
  ; (/RELAUNCH: open the app when it is installed; only a silent install looks at it, the finish page asks otherwise)
  StrCpy $Relaunch 0
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/RELAUNCH" $1
  ${IfNot} ${Errors}
    StrCpy $Relaunch 1
  ${EndIf}
FunctionEnd

Function DesktopShortcut
  CreateShortCut "$DESKTOP\Korat.lnk" "$INSTDIR\korat.exe"
FunctionEnd

Section
  !insertmacro WaitClosed
  SetOutPath "$INSTDIR"
  ; Older builds installed a second executable next to Korat.
  Delete "$INSTDIR\korat-nodes.exe"
  File "${SRC}/korat.exe"
  File "${SRC}/LICENSE"
  File "${SRC}/LICENSE-SERVICE"
  File "${SRC}/THIRD-PARTY-NOTICES.md"
  File "${SRC}/THIRD-PARTY-LICENSES.md"
  WriteUninstaller "$INSTDIR\uninstall.exe"
  CreateShortCut "$SMPROGRAMS\Korat.lnk" "$INSTDIR\korat.exe"

  WriteRegStr HKCU "Software\Korat" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "Korat"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "The Korat Authors"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\korat.exe"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  WriteRegDWORD HKCU "${UNINST_KEY}" "EstimatedSize" $0

  ${If} ${Silent}
  ${AndIf} $Relaunch == 1
    Exec '"$INSTDIR\korat.exe"'
  ${EndIf}
SectionEnd

Section "Uninstall"
  !insertmacro WaitClosed
  Delete "$INSTDIR\korat.exe"
  Delete "$INSTDIR\korat-nodes.exe"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\LICENSE-SERVICE"
  Delete "$INSTDIR\THIRD-PARTY-NOTICES.md"
  Delete "$INSTDIR\THIRD-PARTY-LICENSES.md"
  Delete "$INSTDIR\uninstall.exe"
  ; (only if empty: nothing the user put there goes)
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\Korat.lnk"
  Delete "$DESKTOP\Korat.lnk"
  DeleteRegKey HKCU "${UNINST_KEY}"
  DeleteRegKey HKCU "Software\Korat"
SectionEnd
