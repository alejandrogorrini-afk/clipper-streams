# Instalación

## Windows 10/11
1. Haz doble clic en `Instalar (Windows).bat`. Si Windows muestra "Windows protegió su PC",
   pulsa **Más información → Ejecutar de todas formas**.
2. El instalador usa `winget` (viene con Windows 11; en Windows 10 instala **App Installer**
   desde Microsoft Store) para instalar:
   - **uv** (Python y librerías)
   - **ffmpeg** (corta y codifica el video)
   - **deno** (lo necesita YouTube)
   - **Ollama** y el modelo `qwen3:8b` (la IA que elige los clips, ~5 GB)
3. Al terminar muestra una lista de comprobación. Todo lo marcado ✅ está listo.

La transcripción usa **faster-whisper** en la CPU. La primera vez que generes clips descarga el
modelo de voz (~1,5 GB), así que ese primer trabajo tarda más.

**Más velocidad (opcional):** con una GPU NVIDIA, Clipper usa NVENC automáticamente para
codificar. Con una AMD usa AMF. Si tienes `whisper-cli` (whisper.cpp) instalado y en el PATH,
`uv run clipper setup` descarga su modelo y se usa en lugar de faster-whisper.

## macOS
1. Haz doble clic en `Instalar (Mac).command`. Si macOS dice que no puede abrirlo, haz clic
   derecho → **Abrir** → **Abrir**.
2. El instalador usa **Homebrew** (lo instala si no está; te pedirá tu contraseña de Mac) para
   instalar uv, ffmpeg-full, deno, Ollama y whisper.cpp, y descarga los modelos.
3. En Mac con chip Apple (M1 o superior) la transcripción y la codificación usan la GPU.

## Comprobar
```bash
uv run clipper doctor
```
Muestra qué está listo y qué falta, con la solución para cada punto.

## Problemas comunes
- **"No encontré un transcriptor"**: ejecuta `uv sync` de nuevo dentro de la carpeta.
- **Los clips salen sin título**: Ollama no está abierto. Ábrelo (o en Mac,
  `brew services start ollama`) y vuelve a intentar.
- **Falla un link de YouTube**: actualiza el descargador con `uv lock --upgrade-package yt-dlp`
  y `uv sync`.
- **El puerto está ocupado**: Clipper prueba solo los siguientes (8765 a 8784).
