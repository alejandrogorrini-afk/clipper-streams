"""Cabecera del layout `titulo-video` (videos normales de YouTube sin cámara):
avatar redondo + nombre del canal + suscriptores, y el título del clip en grande.

El avatar se baja una vez por canal con yt-dlp (miniatura `avatar_uncropped` de la página del
canal) y se guarda redondo en `work/channels/`. Todo es "best effort": sin avatar, solo texto.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import httpx
import pysubs2

from .config import Settings
from .utils import read_json, write_json

log = logging.getLogger(__name__)

AVATAR = 128  # px
AVATAR_X, AVATAR_Y = 64, 150  # esquina superior izquierda (debajo de la zona que tapa la app)
TITLE_CY = 415  # centro vertical del título (entre el canal y el video)


@dataclass
class Channel:
    name: str
    followers: int | None = None
    avatar: Path | None = None


def _round_png(data: bytes, out: Path) -> None:
    from PIL import Image, ImageDraw

    img = Image.open(io.BytesIO(data)).convert("RGBA").resize((AVATAR, AVATAR), Image.LANCZOS)
    big = AVATAR * 4  # máscara con antialias
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, big - 1, big - 1), fill=255)
    img.putalpha(mask.resize((AVATAR, AVATAR), Image.LANCZOS))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


def fetch_channel(meta: dict, channels_dir: Path, s: Settings) -> Channel:
    """Nombre, suscriptores y avatar del canal de YouTube del video (cacheado por canal)."""
    name = str(meta.get("uploader") or "")
    handle = str(meta.get("channel_handle") or "")
    if not handle:
        return Channel(name)
    base = channels_dir / f"youtube_{re.sub(r'[^a-z0-9_-]+', '-', handle.lower()).strip('-')[:60]}"
    info_path, png = base.with_suffix(".channel.json"), base.with_suffix(".avatar.png")
    if info_path.exists():
        info = read_json(info_path)
        return Channel(info.get("name") or name, info.get("followers"), png if png.exists() else None)
    followers = None
    try:
        import yt_dlp

        from .ingest import _base_opts

        opts = _base_opts(s) | {"extract_flat": True, "playlist_items": "0", "skip_download": True}
        url = f"https://www.youtube.com/{handle if handle.startswith('@') else 'channel/' + handle}"
        with yt_dlp.YoutubeDL(opts) as ydl:
            ch = ydl.extract_info(url, download=False)
        name = ch.get("channel") or name
        followers = ch.get("channel_follower_count")
        thumbs = {t.get("id"): t.get("url") for t in ch.get("thumbnails") or []}
        if thumbs.get("avatar_uncropped"):
            r = httpx.get(thumbs["avatar_uncropped"], timeout=20, follow_redirects=True)
            r.raise_for_status()
            _round_png(r.content, png)
    except Exception as e:  # noqa: BLE001 - la cabecera funciona sin avatar
        log.warning("No se pudo leer el canal %s (avatar/suscriptores): %s", handle, e)
    write_json(info_path, {"name": name, "followers": followers})
    return Channel(name, followers, png if png.exists() else None)


def fmt_followers(n: int | None) -> str:
    if not n:
        return ""
    if n >= 1_000_000:
        v = f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".").replace(".", ",")
        return f"{v} M de suscriptores"
    if n >= 1000:
        return f"{n // 1000} mil suscriptores"
    return f"{n} suscriptores"


_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")


def clean_title(text: str) -> str:
    """Sin emojis (Montserrat no los tiene: saldrían como cuadrados) ni llaves de ASS."""
    t = _EMOJI.sub("", text or "").replace("{", "(").replace("}", ")").replace("\\", "")
    return re.sub(r"\s+", " ", t).strip().upper()


def title_size(text: str) -> int:
    n = len(text)
    # 3 líneas como mucho entre el canal y el video (render.TV_Y)
    return 112 if n <= 24 else 94 if n <= 40 else 78 if n <= 60 else 64


def ass_events(ch: Channel, title: str, W: int, duration: float,
               font: str = "Montserrat Black") -> tuple[dict, list]:
    """Estilos y eventos ASS de la cabecera (todo el clip)."""
    end = int((duration + 1) * 1000)
    st_name = pysubs2.SSAStyle(fontname="Montserrat ExtraBold", fontsize=54, bold=True,
                               primarycolor=pysubs2.Color(255, 255, 255), outline=0, shadow=0,
                               alignment=pysubs2.Alignment.MIDDLE_LEFT)
    st_title = pysubs2.SSAStyle(fontname=font, fontsize=84, bold=True,
                                primarycolor=pysubs2.Color(255, 255, 255),
                                outlinecolor=pysubs2.Color(0, 0, 0), outline=0, shadow=0,
                                alignment=pysubs2.Alignment.TOP_CENTER, marginl=64, marginr=64)
    ev = []
    x = AVATAR_X + (AVATAR + 28 if ch.avatar else 0)
    cy = AVATAR_Y + AVATAR // 2
    subs = fmt_followers(ch.followers)
    name = clean_title(ch.name).title() if ch.name else ""
    if name:
        ev.append(pysubs2.SSAEvent(start=0, end=end, style="HdrName", layer=1,
                                   text=f"{{\\pos({x},{cy - (22 if subs else 0)})}}{name}"))
    if subs:
        ev.append(pysubs2.SSAEvent(start=0, end=end, style="HdrName", layer=1,
                                   text=f"{{\\pos({x},{cy + 32})\\fs36\\c&HB0B0B0&}}{subs}"))
    t = clean_title(title)
    if t:
        size = title_size(t)
        ev.append(pysubs2.SSAEvent(start=0, end=end, style="HdrTitle", layer=1,
                                   text=f"{{\\an5\\pos({W // 2},{TITLE_CY})\\fs{size}}}{t}"))
    return {"HdrName": st_name, "HdrTitle": st_title}, ev
