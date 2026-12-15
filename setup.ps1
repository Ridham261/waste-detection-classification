# Creates .venv and installs the dependencies. This downloads several hundred MB.
# Requires Python 3.11:  winget install Python.Python.3.11
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Assert-Success {
    if ($LASTEXITCODE -ne 0) { throw "The previous command failed (exit code $LASTEXITCODE)." }
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw "Python launcher not found. Install Python 3.11, then open a new terminal."
    }
    py -3.11 -m venv .venv
    Assert-Success
}

$python = ".venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
Assert-Success
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
Assert-Success
& $python -m pip install -r requirements.txt
Assert-Success

Write-Host "Setup complete. Activate with: .\.venv\Scripts\Activate.ps1"
