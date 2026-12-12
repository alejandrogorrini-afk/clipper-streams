#!/bin/bash
cd "$(dirname "$0")"
[ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
[ -x /usr/local/bin/brew ] && eval "$(/usr/local/bin/brew shellenv)"
if ! command -v uv >/dev/null 2>&1; then
  echo 'Primero ejecuta "Instalar (Mac).command".'; read -n 1 -s; exit 1
fi
brew services start ollama >/dev/null 2>&1 || true
echo "Abriendo Clipper en tu navegador. No cierres esta ventana mientras lo uses."
uv run clipper
