@echo off
cd /d "%~dp0"
where uv >nul 2>nul || (echo Primero ejecuta "Instalar (Windows).bat". & pause & exit /b 1)
echo Abriendo Clipper en tu navegador. No cierres esta ventana mientras lo uses.
uv run clipper
pause
