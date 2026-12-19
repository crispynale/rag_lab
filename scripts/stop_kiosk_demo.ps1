<#
.SYNOPSIS
  Stops the AVARA + rag_lab Thesis Kiosk Demo services started by start_kiosk_demo.ps1.
#>
$RagRoot = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $RagRoot "results\kiosk_demo_pids.json"

if (Test-Path $PidFile) {
    $info = Get-Content $PidFile -Raw | ConvertFrom-Json
    foreach ($p in @($info.rag_lab_pid, $info.avara_pid)) {
        if ($p) {
            Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
            Write-Host "[kiosk-demo] Stopped PID $p" -ForegroundColor Yellow
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "[kiosk-demo] No PID file found at $PidFile" -ForegroundColor Gray
}
& ollama stop gemma4:e2b 2>$null
Write-Host "[kiosk-demo] Done." -ForegroundColor Green
