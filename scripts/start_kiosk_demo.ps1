<#
.SYNOPSIS
  One-command launcher for the full AVARA + rag_lab Thesis Kiosk Demo.
.PARAMETER Mode
  Default RAG contour mode: local (default, gemma4:e2b), hybrid (gpt-6-luna), or cloud.
#>
param(
    [ValidateSet("local", "hybrid", "cloud")]
    [string]$Mode = "local",
    [switch]$AvatarOn
)

$ErrorActionPreference = "Stop"
$RagRoot = Split-Path -Parent $PSScriptRoot
$ParentRoot = Split-Path -Parent $RagRoot
$AvaraMain = Join-Path $ParentRoot "Avara_Widget"
$AvaraWorktree = Join-Path $ParentRoot "Avara_Widget-thesis-rag"
$PidFile = Join-Path $RagRoot "results\kiosk_demo_pids.json"

Write-Host "[kiosk-demo] Checking Ollama (127.0.0.1:11434)..." -ForegroundColor Cyan
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3 | Out-Null
    Write-Host "[kiosk-demo] Ollama is running." -ForegroundColor Green
} catch {
    Write-Host "[kiosk-demo] Starting Ollama server..." -ForegroundColor Yellow
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

$RagPy = Join-Path $RagRoot ".venv\Scripts\python.exe"
$AvaraPy = Join-Path $AvaraMain "backend\.venv\Scripts\python.exe"

$env:RAG_LAB_DEFAULT_MODE = $Mode
if ($Mode -eq "local") {
    if ($AvatarOn) {
        # With 3D avatar ON (+844 MB WebGL VRAM), keep CPU reranker (0 MB VRAM, 5.16 GB peak, 30/30).
        $env:RAG_LAB_RERANKER_DEVICE = "cpu"
    } else {
        # Mission 6: with 3D avatar OFF (default) and startup reranker warmup, GPU reranker passed
        # 2x 30/30 runs at 6.69/6.66 GB <= 7.0 GB (e2e_ttft p50 = 278.2/288.6 ms).
        $env:RAG_LAB_RERANKER_DEVICE = "cuda"
    }
}
Write-Host "[kiosk-demo] Starting rag_lab FastAPI service on http://127.0.0.1:8090 (mode=$Mode, reranker_device=$($env:RAG_LAB_RERANKER_DEVICE))..." -ForegroundColor Cyan
$pRag = Start-Process -FilePath $RagPy `
    -ArgumentList "-m", "uvicorn", "rag_lab.service.app:app", "--host", "127.0.0.1", "--port", "8090" `
    -WorkingDirectory $RagRoot -PassThru -WindowStyle Minimized

Write-Host "[kiosk-demo] Starting AVARA thesis backend on http://127.0.0.1:8080 (worktree: Avara_Widget-thesis-rag)..." -ForegroundColor Cyan
$pAvara = Start-Process -FilePath $AvaraPy `
    -ArgumentList "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8080" `
    -WorkingDirectory (Join-Path $AvaraWorktree "backend") -PassThru -WindowStyle Minimized

New-Item -ItemType Directory -Force -Path (Split-Path $PidFile) | Out-Null
@{ rag_lab_pid = $pRag.Id; avara_pid = $pAvara.Id; mode = $Mode } | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

Start-Sleep -Seconds 4
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:8090/health" -TimeoutSec 10
    Write-Host "[kiosk-demo] rag_lab /health OK: backend=$($h.retriever_backend), docs=$($h.active_docs), vram=$($h.vram_used_mb) MB" -ForegroundColor Green
} catch {
    Write-Host "[kiosk-demo] rag_lab still warming up (check http://127.0.0.1:8090/health in 10s)." -ForegroundColor Yellow
}

Write-Host "[kiosk-demo] Ready! Demo UI: http://127.0.0.1:8090/ | AVARA backend: http://127.0.0.1:8080" -ForegroundColor Green
Write-Host "[kiosk-demo] To stop all services: .\scripts\stop_kiosk_demo.ps1" -ForegroundColor Cyan
