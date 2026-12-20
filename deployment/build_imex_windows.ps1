# Run with a Windows x64 Python environment containing PyInstaller.
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $icon = (Resolve-Path 'static/favicon.ico').Path
    python -m PyInstaller --noconfirm --onefile --windowed --noupx --name CEDOS-IMEX-Windows-x64 --icon $icon --paths . --specpath build/imex --workpath build/imex/work --distpath dist imex/desktop.py
    if ($LASTEXITCODE -ne 0) { throw 'CEDOS-IMEX build failed' }
} finally {
    Pop-Location
}
