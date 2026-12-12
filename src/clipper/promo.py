"""Barra promocional del canal (logo de la plataforma + link), como la de los clips de Kick.

Se dibuja entre la cámara y el gameplay: fondo oscuro con línea del color de la plataforma,
la marca a la izquierda y el link (KICK.COM/XQC) a la derecha. El texto va como eventos ASS
(misma pasada de libass que los subtítulos); el fondo, con `drawbox` de ffmpeg.

Opción `promo`:
- `auto` (por defecto): plataforma y canal del VOD.
- `no`: sin barra.
- texto libre, p. ej. `kick.com/xqc` o `twitch.tv/xqc`: la plataforma se deduce del texto
  (sirve cuando el VOD es de una plataforma y el streamer quiere promocionar otra).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pysubs2

BAR_H = 96
BG = "0x0E0E10"

# color de la marca (RGB) y dominio que se muestra
BRANDS = {
    "kick": ((83, 252, 24), "KICK.COM/"),
    "twitch": ((145, 70, 255), "TWITCH.TV/"),
    "youtube": ((255, 0, 51), "YOUTUBE.COM/@"),
}


@dataclass
class Promo:
    platform: str  # kick | twitch | youtube
    handle: str  # canal sin dominio (xqc, Yair17)

    @property
    def color(self) -> tuple[int, int, int]:
        return BRANDS[self.platform][0]

    @property
    def link(self) -> str:
        return (BRANDS[self.platform][1] + self.handle).upper()

    @property
    def hex(self) -> str:
        r, g, b = self.color
        return f"0x{r:02X}{g:02X}{b:02X}"


def is_valid_spec(v: str) -> bool:
    v = (v or "auto").strip().lower()
    return v in ("auto", "no") or parse_custom(v) is not None


def parse_custom(text: str) -> Promo | None:
    """`kick.com/xqc`, `twitch.tv/xqc`, `youtube.com/@yair17`, `kick:xqc`."""
    t = text.strip().removeprefix("https://").removeprefix("http://").removeprefix("www.")
    m = re.match(r"^(kick\.com/|kick:)@?([\w.-]+)/?$", t, re.I)
    if m:
        return Promo("kick", m.group(2))
    m = re.match(r"^(twitch\.tv/|twitch:)@?([\w.-]+)/?$", t, re.I)
    if m:
        return Promo("twitch", m.group(2))
    m = re.match(r"^(youtube\.com/|youtube:|yt:)@?([\w.-]+)/?$", t, re.I)
    if m:
        return Promo("youtube", m.group(2))
    return None


def resolve(spec: str, platform: str, meta: dict) -> Promo | None:
    spec = (spec or "auto").strip()
    if spec.lower() == "no":
        return None
    if spec.lower() != "auto":
        return parse_custom(spec)
    if platform not in BRANDS:
        return None
    handle = meta.get("channel_handle") or meta.get("uploader_id") or meta.get("uploader") or ""
    handle = re.sub(r"\s+", "", str(handle)).lstrip("@")
    if platform == "twitch":
        handle = handle.lower()
    return Promo(platform, handle) if handle else None


def drawbox(p: Promo, y: int, W: int) -> str:
    """Filtro ffmpeg (sin etiquetas) que pinta el fondo de la barra."""
    return (f"drawbox=x=0:y={y}:w={W}:h={BAR_H}:color={BG}@1:t=fill,"
            f"drawbox=x=0:y={y}:w={W}:h=5:color={p.hex}@1:t=fill,"
            f"drawbox=x=0:y={y + BAR_H - 5}:w={W}:h=5:color={p.hex}@1:t=fill")


def _ass_color(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    return f"&H00{b:02X}{g:02X}{r:02X}&"


def ass_events(p: Promo, y: int, W: int, duration: float, font: str = "Montserrat Black"
               ) -> tuple[dict, list]:
    """Estilo y eventos ASS del texto de la barra (capa 1: debajo de subtítulos y gancho)."""
    style = pysubs2.SSAStyle(fontname=font, fontsize=60, bold=True,
                             primarycolor=pysubs2.Color(255, 255, 255),
                             outlinecolor=pysubs2.Color(0, 0, 0), outline=0, shadow=0,
                             alignment=pysubs2.Alignment.MIDDLE_LEFT, marginl=0, marginr=0)
    cy = y + BAR_H // 2
    end = int((duration + 1) * 1000)
    col = _ass_color(p.color)
    ev: list = []

    def add(text: str) -> None:
        ev.append(pysubs2.SSAEvent(start=0, end=end, style="Promo", layer=1, text=text))

    x = 40
    if p.platform == "youtube":
        # rectángulo rojo redondeado con el triángulo blanco, y "YouTube"
        add(f"{{\\an7\\pos({x},{cy - 26})\\c{col}\\p1}}"
            "m 10 0 l 64 0 b 70 0 74 4 74 10 l 74 42 b 74 48 70 52 64 52 l 10 52 "
            "b 4 52 0 48 0 42 l 0 10 b 0 4 4 0 10 0{\\p0}")
        add(f"{{\\an7\\pos({x + 28},{cy - 13})\\c&H00FFFFFF&\\p1}}m 0 0 l 22 13 l 0 26{{\\p0}}")
        add(f"{{\\an4\\pos({x + 88},{cy + 2})\\fs54\\fnMontserrat ExtraBold}}YouTube")
    elif p.platform == "twitch":
        add(f"{{\\an4\\pos({x},{cy + 2})\\c{col}\\fs62}}twitch")
    else:
        add(f"{{\\an4\\pos({x},{cy + 2})\\c{col}\\fs70\\fsp2}}KICK")
    # link a la derecha, achicado si es muy largo
    size = 46 if len(p.link) <= 22 else max(30, int(46 * 22 / len(p.link)))
    add(f"{{\\an6\\pos({W - 40},{cy + 2})\\fs{size}\\fnMontserrat ExtraBold}}{p.link}")
    return {"Promo": style}, ev
