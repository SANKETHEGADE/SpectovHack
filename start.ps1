$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

if (-not (Test-Path (Join-Path $RootDir "frontend\node_modules"))) {
    Write-Host "Installing frontend dependencies..." -ForegroundColor Cyan
    Push-Location (Join-Path $RootDir "frontend")
    npm install
    Pop-Location
}

Write-Host "Starting MemoryMesh FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$BackendProc = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $RootDir `
    -PassThru `
    -NoNewWindow

try {
    Start-Sleep -Seconds 2
    Write-Host "Starting MemoryMesh React UI on http://localhost:5173 ..." -ForegroundColor Green
    Write-Host "Open http://localhost:5173 and click 'Load Demo Scenarios' (Press Ctrl+C to stop both)." -ForegroundColor Yellow
    Push-Location (Join-Path $RootDir "frontend")
    npm run dev
}
finally {
    Pop-Location -ErrorAction SilentlyContinue
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Write-Host "Stopping backend (PID $($BackendProc.Id))..." -ForegroundColor DarkGray
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
