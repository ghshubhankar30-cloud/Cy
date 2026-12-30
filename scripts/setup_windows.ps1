# One-time setup on Windows. Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# For an RTX 50-series card add: -Cuda cu128
param([string]$Cuda = "cu126")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Invoke-Step([string]$Name, [scriptblock]$Action) {
    Write-Host "== $Name"
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit code $LASTEXITCODE)" }
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found. Install Python 3.12 from python.org, tick 'Add to PATH', and run this again."
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Invoke-Step "Create virtual environment" { python -m venv .venv }
}
$py = ".venv\Scripts\python.exe"
Invoke-Step "Update pip" { & $py -m pip install --quiet --upgrade pip }

$hasGpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($hasGpu) {
    Invoke-Step "Install PyTorch for NVIDIA ($Cuda)" { & $py -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda" }
}
Invoke-Step "Install requirements" { & $py -m pip install -r requirements.txt }
Invoke-Step "Check GPU" { & $py -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - train on Kaggle instead, see HANDOFF.md')" }
Invoke-Step "Run tests" { & $py -m pytest tests -q }

$drive = Get-PSDrive (Get-Location).Drive.Name
$free = [math]::Round($drive.Free / 1GB)
Write-Host "Free space on this drive: $free GB (the 224px data needs about 80 GB)"
Write-Host "SETUP COMPLETE"
