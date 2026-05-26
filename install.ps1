param(
    [string]$VenvPath = "$env:USERPROFILE\ollama-router-env"
)

Write-Host "[+] Installing Ollama Smart Router"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python is required. Install Python 3.10+ first."
    exit 1
}

python -m venv $VenvPath
& "$VenvPath\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
& "$VenvPath\Scripts\pip.exe" install -e .

if (-not (Test-Path ".\config.yaml")) {
    Copy-Item ".\config.example.yaml" ".\config.yaml"
}

Write-Host ""
Write-Host "[+] Install complete."
Write-Host ""
Write-Host "Start router with:"
Write-Host "  $VenvPath\Scripts\ollama-smart-router.exe --config config.yaml --host 0.0.0.0 --port 8088"
Write-Host ""
Write-Host "Then configure Hermes Agent:"
Write-Host "  API base URL: http://localhost:8088/v1"
Write-Host "  API mode: Chat Completions"
Write-Host "  Model name: ollama-smart-router"
