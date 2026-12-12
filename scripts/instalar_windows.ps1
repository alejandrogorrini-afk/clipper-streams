# Instala todo lo que Clipper necesita en Windows 10/11.
# Se ejecuta desde "Instalar (Windows).bat"; no hace falta abrir PowerShell a mano.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Paso($texto) { Write-Host ""; Write-Host "== $texto ==" -ForegroundColor Cyan }

if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    Write-Host "Falta 'winget' (App Installer). Instálalo desde Microsoft Store y vuelve a abrir este instalador." -ForegroundColor Red
    exit 1
}

Paso "Programas (uv, ffmpeg, deno, Ollama)"
$pkgs = @("astral-sh.uv", "Gyan.FFmpeg", "DenoLand.Deno", "Ollama.Ollama")
foreach ($p in $pkgs) {
    winget install --id $p -e --silent --accept-source-agreements --accept-package-agreements
    # winget devuelve error si ya estaba instalado; no es un problema.
}

# Refrescar el PATH en esta ventana para encontrar lo recién instalado.
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
            [System.Environment]::GetEnvironmentVariable("Path", "User")

Paso "Dependencias de Python (puede tardar unos minutos la primera vez)"
uv sync

Paso "Modelos de detección de caras y fuentes"
uv run clipper setup

Paso "Modelo de IA para elegir los clips (unos 5 GB, solo la primera vez)"
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    ollama pull qwen3:8b
} else {
    Write-Host "No encontré Ollama. Cierra esta ventana, vuelve a abrir el instalador y debería aparecer." -ForegroundColor Yellow
}

Paso "Comprobación final"
uv run clipper doctor
Write-Host ""
Write-Host "Listo. Para usarlo, haz doble clic en 'Abrir Clipper.bat'." -ForegroundColor Green
