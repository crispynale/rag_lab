<#
.SYNOPSIS
    Launches Google Chrome with the AVARA Thesis Chrome Extension preloaded
    and a dedicated persistent kiosk profile (no manual chrome://extensions setup needed).
#>
param(
    [string]$Url = "http://127.0.0.1:8090/",
    [string]$ExtensionDir = "D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag\dist-extension",
    [string]$ProfileDir = "$env:LOCALAPPDATA\AvaraKioskChromeProfile",
    [int]$DebugPort = 0
)

$ErrorActionPreference = "Stop"

$chromeCandidates = @(
    "C:\Program Files\Google\Chrome\Application\chrome.exe",
    "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
)
$chrome = $chromeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $chrome) {
    throw "Google Chrome not found in standard installation paths."
}
if (-not (Test-Path (Join-Path $ExtensionDir "manifest.json"))) {
    throw "Extension manifest.json not found in $ExtensionDir. Run 'npm run build:extension' first."
}

New-Item -ItemType Directory -Force -Path $ProfileDir | Out-Null

$argsList = @(
    "--user-data-dir=$ProfileDir",
    "--load-extension=$ExtensionDir",
    "--no-first-run",
    "--no-default-browser-check",
    $Url
)
if ($DebugPort -gt 0) {
    $argsList = @("--remote-debugging-port=$DebugPort") + $argsList
}

Write-Host "[launch_kiosk_chrome] Starting Chrome with AVARA Thesis extension..."
Write-Host "  Extension: $ExtensionDir"
Write-Host "  Profile:   $ProfileDir"
Write-Host "  URL:       $Url"
Start-Process -FilePath $chrome -ArgumentList $argsList
