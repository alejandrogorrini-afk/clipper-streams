#!/bin/bash
# Instala todo lo que Clipper necesita en macOS (Apple Silicon o Intel).
# Se ejecuta desde "Instalar (Mac).command".
set -e
cd "$(dirname "$0")/.."

paso() { echo; echo "== $1 =="; }

if ! command -v brew >/dev/null 2>&1; then
  paso "Homebrew"
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
  [ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
  [ -x /usr/local/bin/brew ] && eval "$(/usr/local/bin/brew shellenv)"
fi

paso "Programas (uv, ffmpeg con subtítulos, deno, Ollama, whisper.cpp)"
brew install uv ffmpeg-full deno ollama whisper-cpp

# ffmpeg-full no se enlaza en el PATH: lo apuntamos en .env.
FF="$(brew --prefix ffmpeg-full)/bin"
touch .env
grep -q '^CLIPPER_FFMPEG_BIN=' .env || echo "CLIPPER_FFMPEG_BIN=$FF/ffmpeg" >> .env
grep -q '^CLIPPER_FFPROBE_BIN=' .env || echo "CLIPPER_FFPROBE_BIN=$FF/ffprobe" >> .env

paso "Dependencias de Python (puede tardar unos minutos la primera vez)"
uv sync

paso "Modelos (caras, fuentes y transcripción)"
uv run clipper setup

paso "Modelo de IA para elegir los clips (unos 5 GB, solo la primera vez)"
brew services start ollama >/dev/null 2>&1 || true
sleep 3
ollama pull qwen3:8b

paso "Comprobación final"
uv run clipper doctor
echo
echo "Listo. Para usarlo, haz doble clic en 'Abrir Clipper.command'."
