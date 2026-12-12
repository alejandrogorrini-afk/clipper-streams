"""Línea de comandos: `clipper <comando>`."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import urllib.request
from pathlib import Path

from .config import get_settings
from .models import JobSpec
from .utils import setup_logging

WHISPER_CPP_MODEL = ("ggml-large-v3-turbo.bin",
                     "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin")
MODELS = {
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
FONTS = {
    "Montserrat-ExtraBold.ttf": "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-ExtraBold.ttf",
    "Montserrat-Black.ttf": "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-Black.ttf",
    "Montserrat-SemiBold.ttf": "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-SemiBold.ttf",
}


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"✓ {dest.name} ya existe")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"↓ {dest.name} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def cmd_run(a: argparse.Namespace) -> None:
    from .pipeline import run_job

    s = get_settings()
    kw = dict(url=a.url, language=a.lang, n_clips=a.clips, dur_min=a.min, dur_max=a.max,
              facecam=a.facecam, chat=a.chat, layout=a.layout, promo=a.promo, tema=a.tema)
    if a.job_id:
        kw["job_id"] = a.job_id
    spec = JobSpec(**kw)
    res = run_job(spec, s, lambda st, p: logging.getLogger("progreso").info("%s %d%%", st, p * 100))
    print(f"\n✅ {len(res['clips'])} clips en {res['folder']} ({res['elapsed_s']} s)")


def cmd_app(a: argparse.Namespace) -> None:
    from .app import serve

    serve(get_settings(), port=a.port, open_browser=not a.no_browser)


def cmd_setup(a: argparse.Namespace) -> None:
    s = get_settings()
    for name, url in MODELS.items():
        _download(url, s.models_dir / name)
    for name, url in FONTS.items():
        _download(url, s.fonts_dir / name)
    if s.whisper_backend in ("auto", "whispercpp") and (
            shutil.which(s.whisper_cpp_bin) or Path(s.whisper_cpp_bin).is_file()):
        _download(WHISPER_CPP_MODEL[1], s.whisper_model_path)
    print("✅ Modelos y fuentes listos")


def cmd_doctor(a: argparse.Namespace) -> None:
    from .doctor import ready, run_checks
    from .render import pick_encoder

    s = get_settings()
    checks = run_checks(s)
    for c in checks:
        mark = "✅" if c.ok else ("❌" if c.required else "⚠️ ")
        print(f"{mark} {c.label}" + ("" if c.ok else f"  → {c.hint}"))
    try:
        print(f"   encoder de video: {pick_encoder(s)}")
    except Exception:  # noqa: BLE001
        pass
    print("\nTodo listo" if ready(checks) else "\nFalta algo obligatorio (❌): revisa docs/INSTALAR.md")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="clipper", description="Clips verticales de VODs y videos")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd")

    ap = sub.add_parser("app", help="Abre la app en el navegador (por defecto)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="No abrir el navegador")
    ap.set_defaults(func=cmd_app)

    r = sub.add_parser("run", help="Procesa un VOD o video desde la terminal")
    r.add_argument("url")
    r.add_argument("--lang", default="auto", choices=["auto", "es", "en"])
    r.add_argument("--clips", default="auto", help="auto (según calidad) | número fijo")
    r.add_argument("--min", type=float, default=20)
    r.add_argument("--max", type=float, default=60)
    r.add_argument("--facecam", default="auto",
                   help="auto | ninguna | sup-izq/sup-der/med-izq/med-der/inf-izq/inf-der | x,y,w,h en %%")
    r.add_argument("--chat", default="auto", help="auto (chat replay dibujado) | no | x,y,w,h en %%")
    r.add_argument("--layout", default="auto",
                   choices=["auto", "cam-juego-chat", "facecam-split", "juego-chat", "blur-fit",
                            "center-crop", "titulo-video"])
    r.add_argument("--promo", default="auto",
                   help="auto (canal del VOD) | no | link a promocionar: twitch.tv/canal, kick.com/canal, youtube.com/@canal")
    r.add_argument("--tema", default="auto", help="auto (se deduce del VOD) | juego/tema: Minecraft, Valorant...")
    r.add_argument("--job-id", default=None, help="Reutiliza un trabajo (reanuda / re-renderiza)")
    r.set_defaults(func=cmd_run)

    sub.add_parser("setup", help="Descarga modelos y fuentes").set_defaults(func=cmd_setup)
    sub.add_parser("doctor", help="Comprueba que todo esté instalado").set_defaults(func=cmd_doctor)

    a = p.parse_args(argv)
    if not a.cmd:  # sin comando: abrir la app
        a = p.parse_args([*(argv or sys.argv[1:]), "app"])
    s = get_settings()
    setup_logging(logging.DEBUG if a.verbose else logging.INFO, s.work_dir / "clipper.log")
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
