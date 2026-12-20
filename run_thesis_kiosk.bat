@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "RAG_DIR=%~dp0"
for %%I in ("%~dp0..\Avara_Widget") do set "AVARA_DIR=%%~fI"

echo ==================================================
echo   AVARA + rag_lab Corporate Chat Widget - Quick Start
echo ==================================================
echo   rag_lab:      %RAG_DIR%
echo   Avara_Widget: %AVARA_DIR%
echo.

REM 1. Check / start Ollama (127.0.0.1:11434)
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
if %errorlevel% neq 0 (
  echo [1/4] Starting Ollama server...
  start "Ollama Server" /min cmd /c "ollama serve"
  timeout /t 3 /nobreak >nul
) else (
  echo [1/4] Ollama already running on 127.0.0.1:11434.
)

REM 2. Start rag_lab Corporate RAG Service (127.0.0.1:8090)
REM Default profile: local (gemma4:e2b) + GPU reranker (safe for showAvatar=false; <=6.7 GB VRAM).
REM If you turn 3D avatar ON, change RAG_LAB_RERANKER_DEVICE=cpu below.
echo [2/4] Starting rag_lab RAG Service: http://127.0.0.1:8090
start "rag_lab RAG Service (8090)" cmd /k "cd /d ""%RAG_DIR%"" && set RAG_LAB_DEFAULT_MODE=local && set RAG_LAB_OLLAMA_MODEL=gemma4:e2b && set RAG_LAB_RERANKER_DEVICE=cuda && .venv\Scripts\python.exe -m uvicorn rag_lab.service.app:app --host 127.0.0.1 --port 8090"
timeout /t 3 /nobreak >nul

REM 3. Start AVARA Backend (127.0.0.1:8080) from Avara_Widget (main includes thesis/rag-integration)
echo [3/4] Starting AVARA Backend: http://127.0.0.1:8080
start "AVARA Backend (8080)" cmd /k "cd /d ""%AVARA_DIR%\backend"" && .venv\Scripts\python.exe server.py"
timeout /t 3 /nobreak >nul

REM 4. Start AVARA Frontend (http://127.0.0.1:5173)
echo [4/4] Starting AVARA Frontend: http://127.0.0.1:5173
start "AVARA Frontend (5173)" cmd /k "cd /d ""%AVARA_DIR%"" && npm run dev -- --host 127.0.0.1 --port 5173"
timeout /t 4 /nobreak >nul

echo.
echo ==================================================
echo   Ready! Opening in browser:
echo   - AVARA Widget:   http://127.0.0.1:5173
echo   - rag_lab Demo:   http://127.0.0.1:8090/
echo   (In AVARA Settings -> RAG Provider -> rag_lab Thesis)
echo ==================================================
start "" "http://127.0.0.1:5173"
start "" "http://127.0.0.1:8090/"
endlocal
