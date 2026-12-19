# One-command launcher for rag_lab FastAPI service (localhost-only by default)
param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8090,
    [ValidateSet("bm25", "full")]
    [string]$Retriever = "bm25",
    [string]$IngestRun = "c22_docling_md_recursive_400_60_t1"
)
$Root = Split-Path -Parent $PSScriptRoot
$env:RAG_LAB_RETRIEVER = $Retriever
$env:RAG_LAB_INGEST_RUN = $IngestRun
$Py = if ($Retriever -eq "full") { Join-Path $Root ".venv-retrieval\Scripts\python.exe" } else { Join-Path $Root ".venv\Scripts\python.exe" }
Write-Host "Starting rag_lab service on http://${HostAddr}:${Port} (retriever=$Retriever, ingest=$IngestRun)..."
& $Py -m uvicorn rag_lab.service.app:app --host $HostAddr --port $Port
