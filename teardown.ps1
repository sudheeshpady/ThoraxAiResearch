Write-Host "Stopping VisiMed-ML services..."

function Stop-ProcTree($pid, $label) {
    $proc = Get-Process -Id $pid -ErrorAction SilentlyContinue
    if ($proc) {
        Write-Host "Killing $label (PID $pid) and children..."
        # Kill child processes
        $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $pid" -ErrorAction SilentlyContinue
        foreach ($child in $children) {
            Stop-Process -Id $child.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue
    }
}

# Kill by saved PIDs (most reliable)
if (Test-Path ".pids\backend.pid") {
    $bp = Get-Content ".pids\backend.pid"
    Stop-ProcTree $bp "Backend"
    Remove-Item ".pids\backend.pid" -ErrorAction SilentlyContinue
}
if (Test-Path ".pids\frontend.pid") {
    $fp = Get-Content ".pids\frontend.pid"
    Stop-ProcTree $fp "Frontend"
    Remove-Item ".pids\frontend.pid" -ErrorAction SilentlyContinue
}

# Fallback: kill by port
function Stop-Port($port, $label) {
    $conns = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
    if ($conns) {
        $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
        foreach ($p in $pids) {
            Stop-ProcTree $p "$label (port $port)"
        }
    }
}

Stop-Port 3000 "Frontend"
Stop-Port 3001 "Frontend"
Stop-Port 8000 "Backend"

Remove-Item ".pids" -Recurse -ErrorAction SilentlyContinue

Write-Host "Teardown complete!"
