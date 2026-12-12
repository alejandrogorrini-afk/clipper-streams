# Componentes de terceros

Clipper incluye o descarga estos archivos, cada uno con su propia licencia:

- **Montserrat** (fuentes en `assets/fonts/`), de Julieta Ulanovsky y colaboradores.
  SIL Open Font License 1.1. https://github.com/JulietaUla/Montserrat
- **YuNet** (`models/face_detection_yunet_2023mar.onnx`) y **SFace**
  (`face_recognition_sface_2021dec.onnx`, se descarga con `clipper setup`), de OpenCV Zoo.
  Ver la licencia de cada modelo en https://github.com/opencv/opencv_zoo
- **Whisper large-v3-turbo** (modelo de voz, se descarga al usarlo), de OpenAI. Licencia MIT.
- **Qwen3** (modelo de lenguaje vía Ollama), de Alibaba. Licencia Apache 2.0.

Programas que se instalan aparte, con sus propias licencias: ffmpeg (LGPL/GPL según la
compilación), yt-dlp (Unlicense), Ollama (MIT), uv (MIT/Apache 2.0), deno (MIT),
whisper.cpp (MIT). Las librerías de Python y sus versiones están en `pyproject.toml` y `uv.lock`.
