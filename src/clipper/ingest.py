"""Descarga con yt-dlp: metadatos, audio completo y secciones de vídeo."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import yt_dlp
from yt_dlp.utils import download_range_func

from .config import Settings
from .utils import read_json, run, write_json

log = logging.getLogger(__name__)

AUDIO_SR = 16000


class _YdlLogger:
    def debug(self, msg: str) -> None:
        if not msg.startswith("[download]"):
            log.debug(msg)

    def info(self, msg: str) -> None:
        log.debug(msg)

    def warning(self, msg: str) -> None:
        log.warning(msg)

    def error(self, msg: str) -> None:
        log.error(msg)


def _base_opts(s: Settings) -> dict[str, Any]:
    import os

    ff_dir = os.path.dirname(s.ffmpeg_bin)
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": False,
        "noprogress": True,
        "logger": _YdlLogger(),
        "retries": 10,
        "fragment_retries": 10,
        "concurrent_fragment_downloads": 8,
    }
    if ff_dir:
        opts["ffmpeg_location"] = ff_dir
    if s.cookies_file:
        opts["cookiefile"] = str(s.cookies_file)
    if s.cookies_from_browser:
        opts["cookiesfrombrowser"] = (s.cookies_from_browser,)
    return opts


def local_path(url: str) -> Path | None:
    """Ruta de un archivo de video del propio equipo (grabación de OBS, descarga, etc.) o None."""
    u = (url or "").strip().strip('"')
    if u.lower().startswith("file://"):
        from urllib.parse import unquote, urlparse

        u = unquote(urlparse(u).path)
        if len(u) > 2 and u[0] == "/" and u[2] == ":":  # file:///C:/... en Windows
            u = u[1:]
    if not u or u.lower().startswith(("http://", "https://")):
        return None
    p = Path(u).expanduser()
    return p if p.is_file() else None


def local_metadata(path: Path, s: Settings) -> dict[str, Any]:
    import json

    p = run([s.ffprobe_bin, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
             "-of", "json", path])
    info = json.loads(p.stdout or "{}")
    video = next((st for st in info.get("streams", []) if st.get("codec_type") == "video"), {})
    return {"id": path.stem, "title": path.stem, "uploader": "", "channel_handle": None, "categories": [],
            "duration": float(info.get("format", {}).get("duration") or 0), "extractor": "local",
            "webpage_url": "", "heatmap": [], "has_live_chat": False, "was_live": True,
            "width": video.get("width"), "height": video.get("height"), "media_url": str(path)}


def meta_from_info(info: dict[str, Any], url: str) -> dict[str, Any]:
    return {
        "id": info.get("id"),
        "title": info.get("title"),
        "uploader": info.get("uploader") or info.get("channel"),
        "channel_handle": info.get("uploader_id"),
        "categories": info.get("categories") or ([info["game"]] if info.get("game") else []),  # YouTube: "@canal"; Twitch: login
        "duration": float(info.get("duration") or 0),
        "extractor": (info.get("extractor_key") or "").lower(),
        "webpage_url": info.get("webpage_url") or url,
        "heatmap": info.get("heatmap") or [],
        "has_live_chat": "live_chat" in (info.get("subtitles") or {}),
        # ¿Viene de un directo? (YouTube: video normal editado vs. VOD de stream; ver `is_edited_video`)
        "was_live": bool(info.get("was_live")) or info.get("live_status") in ("was_live", "post_live", "is_live"),
        "width": info.get("width"),
        "height": info.get("height"),
        "media_url": url,
    }


def fetch_metadata(url: str, job_dir: Path, s: Settings) -> dict[str, Any]:
    """Metadatos esenciales del VOD (cacheados en meta.json). Si el link es un directo en curso
    (o el canal de alguien en directo) se congela lo emitido hasta ahora (ver live.py)."""
    path = job_dir / "meta.json"
    if path.exists():
        return read_json(path)
    local = local_path(url)
    if local is not None:
        meta = local_metadata(local, s)
        write_json(path, meta)
        return meta
    from . import live
    from .models import detect_platform

    platform = detect_platform(url)
    info = None
    if platform == "youtube":
        info = live.yt_info(url, s)  # traduce "el canal no está en directo" a un error claro
    meta = live.snapshot(url, platform, job_dir, s, info=info)
    if meta is not None:
        write_json(path, meta)
        return meta
    if platform == "kick":
        from . import kick

        meta = kick.fetch_video(url)
        write_json(path, meta)
        return meta
    if info is None:
        with yt_dlp.YoutubeDL(_base_opts(s)) as ydl:
            info = ydl.extract_info(url, download=False)
    meta = meta_from_info(info, url)
    write_json(path, meta)
    return meta


def download_audio(url: str, job_dir: Path, s: Settings) -> Path:
    """Descarga solo el audio y lo convierte a WAV mono 16 kHz (acceso aleatorio exacto)."""
    wav = job_dir / "audio.wav"
    if wav.exists():
        return wav
    local = local_path(url)
    if local is not None:
        tmp = job_dir / "audio.tmp.wav"
        extract_wav(local, tmp, s)
        tmp.replace(wav)
        return wav
    raw_tmpl = str(job_dir / "audio_raw.%(ext)s")
    opts = _base_opts(s) | {
        # Twitch/YouTube tienen pista solo-audio; Kick a veces no → peor vídeo con audio
        "format": "bestaudio/worst[acodec!=none]/worst",
        "outtmpl": raw_tmpl,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    raw = next(p for p in job_dir.glob("audio_raw.*") if not p.name.endswith(".part"))
    tmp = job_dir / "audio.tmp.wav"
    run([s.ffmpeg_bin, "-y", "-v", "error", "-i", raw, "-vn", "-ac", "1", "-ar", str(AUDIO_SR),
         "-c:a", "pcm_s16le", tmp])
    tmp.replace(wav)
    raw.unlink(missing_ok=True)
    return wav


def download_section(url: str, start: float, end: float, out_path: Path, s: Settings) -> Path:
    """Descarga solo el tramo [start, end] del vídeo (con algo de imprecisión en los bordes)."""
    if out_path.exists():
        return out_path
    local = local_path(url)
    if local is not None:  # copia sin recodificar; align.py corrige el desfase del keyframe
        tmp = out_path.with_name(out_path.stem + ".tmp.mp4")
        run([s.ffmpeg_bin, "-y", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-i", local,
             "-t", f"{end - max(0.0, start):.3f}", "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
             "-avoid_negative_ts", "make_zero", tmp])
        tmp.replace(out_path)
        return out_path
    h = s.max_height
    opts = _base_opts(s) | {
        "format": f"bv*[height<={h}]+ba/b[height<={h}]/bv*+ba/b",
        "download_ranges": download_range_func(None, [(max(0.0, start), end)]),
        "force_keyframes_at_cuts": False,
        "merge_output_format": "mp4",
        "outtmpl": str(out_path.with_suffix("")) + ".%(ext)s",
    }
    # Los CDN (sobre todo YouTube) a veces cortan una descarga: se reintenta antes de fallar
    for attempt in range(3):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            break
        except yt_dlp.utils.DownloadError:
            for junk in out_path.parent.glob(out_path.stem + ".*"):
                junk.unlink(missing_ok=True)
            if attempt == 2:
                raise
            log.warning("Descarga del tramo %.0f-%.0f falló; reintento %d/2", start, end, attempt + 1)
            time.sleep(5 * (attempt + 1))
    produced = [p for p in out_path.parent.glob(out_path.stem + ".*")
                if p.suffix in {".mp4", ".mkv", ".webm", ".ts"}]
    if not produced:
        raise RuntimeError(f"yt-dlp no produjo el tramo {start:.0f}-{end:.0f}")
    produced[0].replace(out_path)
    return out_path


def extract_wav(src: Path, out: Path, s: Settings, start: float | None = None,
                duration: float | None = None) -> Path:
    cmd: list[Any] = [s.ffmpeg_bin, "-y", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", src]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(AUDIO_SR), "-c:a", "pcm_s16le", out]
    run(cmd)
    return out
