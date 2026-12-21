# Build with an x64 Python environment containing PyInstaller and the IMEX dependencies.
param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $icon = (Resolve-Path 'static/favicon.ico').Path
    $licenses = (Resolve-Path 'imex/licenses').Path
    & $Python -m PyInstaller --noconfirm --onefile --windowed --noupx --name CEDOS-IMEX-Windows-x64 --icon $icon --paths . --specpath build/imex --workpath build/imex/work --distpath dist --collect-all libusb_package --hidden-import usb.backend.libusb1 --copy-metadata pyserial --copy-metadata pyusb --copy-metadata libusb-package --add-data "${licenses}:licenses" imex/desktop.py
    if ($LASTEXITCODE -ne 0) { throw 'CEDOS-IMEX build failed' }
} finally {
    Pop-Location
}
