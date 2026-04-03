New-Item -ItemType Directory -Force -Path ".pids" | Out-Null

Write-Host "Starting VisiMed-ML Backend (Port 8000)..."
$backend = Start-Process "cmd.exe" -ArgumentList "/k `".venv\Scripts\activate.bat && python backend\main.py`"" -WindowStyle Normal -PassThru
$backend.Id | Out-File -FilePath ".pids\backend.pid" -Encoding ascii
Write-Host "  Backend PID: $($backend.Id)"

Write-Host "Starting VisiMed-ML Frontend (Port 3000)..."
$frontend = Start-Process "cmd.exe" -ArgumentList "/k `"cd frontend && npm run dev`"" -WindowStyle Normal -PassThru
$frontend.Id | Out-File -FilePath ".pids\frontend.pid" -Encoding ascii
Write-Host "  Frontend PID: $($frontend.Id)"

Write-Host ""
Write-Host "Services launched."
Write-Host "  Backend:  http://localhost:8000"
Write-Host "  Frontend: http://localhost:3000"
Write-Host ""
Write-Host "Run .\teardown.ps1 to stop all services."
