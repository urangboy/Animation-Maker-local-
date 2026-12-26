; Anim Maker NSIS Windows Installer Script
; Builds a native Windows setup executable (AnimMaker-Setup.exe) with Desktop shortcut & clean Uninstaller.

!define APP_NAME "Anim Maker"
!define APP_VERSION "1.0.0"
!define UNINSTALL_REG "Software\Microsoft\Windows\CurrentVersion\Uninstall\AnimMaker"

Name "${APP_NAME} v${APP_VERSION}"
OutFile "dist\AnimMaker-Setup-v${APP_VERSION}.exe"
InstallDir "$LOCALAPPDATA\Anim Maker"
RequestExecutionLevel user
ShowInstDetails show
ShowUninstDetails show

Page directory
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Section "Install Anim Maker" SecMain
    SetOutPath "$INSTDIR"

    File "..\Install-and-Run.bat"
    File "..\setup-and-start.bat"
    File "..\Uninstall.bat"
    File "..\README.md"
    File "..\LICENSE"
    File "..\VERSION"
    File "..\CHANGELOG.md"
    File "..\requirements.txt"

    SetOutPath "$INSTDIR\app"
    File /r /x "__pycache__" /x "uploads" /x "library" /x "bone_mappings.json" "..\app\*.*"

    SetOutPath "$INSTDIR\docs"
    File /r "..\docs\*.*"

    SetOutPath "$INSTDIR\models"
    File "..\models\.gitkeep"
    File "..\models\README.md"

    SetOutPath "$INSTDIR\output"
    File "..\output\.gitkeep"

    ; Start Menu & Desktop Shortcuts
    CreateDirectory "$SMPROGRAMS\${APP_NAME}"
    CreateShortCut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\Install-and-Run.bat" "" "" 0
    CreateShortCut "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk" "$INSTDIR\Uninstall.exe" "" "" 0
    CreateShortCut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\Install-and-Run.bat" "" "" 0

    ; Uninstaller registration
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    WriteRegStr HKCU "${UNINSTALL_REG}" "DisplayName" "${APP_NAME}"
    WriteRegStr HKCU "${UNINSTALL_REG}" "DisplayVersion" "${APP_VERSION}"
    WriteRegStr HKCU "${UNINSTALL_REG}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegStr HKCU "${UNINSTALL_REG}" "InstallLocation" "$INSTDIR"

    MessageBox MB_YESNO|MB_ICONQUESTION "Anim Maker is installed!$\n$\nDo you want to launch first-time setup now? (Checks PC, installs PyTorch/packages, and downloads ~518 MB AI models)" IDYES launch_now IDNO skip_launch
    launch_now:
        Exec '"$INSTDIR\Install-and-Run.bat"'
    skip_launch:
SectionEnd

Section "Uninstall"
    Delete "$DESKTOP\${APP_NAME}.lnk"
    RMDir /r "$SMPROGRAMS\${APP_NAME}"

    ; Remove application, python environment, and downloaded AI models cleanly
    RMDir /r "$INSTDIR\.venv"
    RMDir /r "$INSTDIR\models"
    RMDir /r "$INSTDIR\app"
    RMDir /r "$INSTDIR\docs"
    Delete "$INSTDIR\Install-and-Run.bat"
    Delete "$INSTDIR\setup-and-start.bat"
    Delete "$INSTDIR\Uninstall.bat"
    Delete "$INSTDIR\README.md"
    Delete "$INSTDIR\LICENSE"
    Delete "$INSTDIR\VERSION"
    Delete "$INSTDIR\CHANGELOG.md"
    Delete "$INSTDIR\requirements.txt"
    Delete "$INSTDIR\Uninstall.exe"

    ; Keep user output folder unless empty
    RMDir "$INSTDIR\output"
    RMDir "$INSTDIR"

    DeleteRegKey HKCU "${UNINSTALL_REG}"
SectionEnd
