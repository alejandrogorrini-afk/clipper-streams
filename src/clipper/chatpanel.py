"""Panel de chat dibujado a partir del chat replay (mensajes reales del VOD con su autor y color).

Se genera como eventos ASS (los mismos que los subtítulos), así no hace falta detectar ni
recortar el chat que el streamer tenga en pantalla, y funciona aunque no lo tenga.

- Mensajes nuevos entran por abajo; los anteriores suben con una animación corta.
- En picos de hype el chat va demasiado rápido para leerse: se muestra una muestra a un ritmo
  máximo (`chat_max_msgs_per_s`).
- El ajuste de línea se calcula midiendo el texto con la misma fuente (Pillow).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pysubs2

# Paleta por defecto de Twitch para usuarios sin color
DEFAULT_COLORS = ["#FF0000", "#0000FF", "#00FF00", "#B22222", "#FF7F50", "#9ACD32", "#FF4500",
                  "#2E8B57", "#DAA520", "#D2691E", "#5F9EA0", "#1E90FF", "#FF69B4", "#8A2BE2",
                  "#00FF7F"]
EMOTE_RE = re.compile(r"\[emote:\d+:([^\]]+)\]")
BOTS = {"nightbot", "streamelements", "streamlabs", "fossabot", "moobot", "wizebot", "botrix",
        "kickbot", "sery_bot", "soundalerts", "pokemoncommunitygame", "commanderroot"}


def is_bot(author: str) -> bool:
    a = author.lower()
    return a in BOTS or a.endswith("bot") or a.endswith("_bot")


@dataclass
class Panel:
    x: int
    y: int
    w: int
    h: int


@dataclass
class ChatStyle:
    font: str = "Montserrat SemiBold"
    name_font: str = "Montserrat ExtraBold"
    size: int = 46
    pad_x: int = 36
    pad_y: int = 24
    line_gap: float = 1.22
    msg_gap: int = 12
    max_rate: float = 3.0  # mensajes/segundo como máximo
    history_s: float = 25.0  # mensajes previos al clip que ya se ven al empezar


def clean_text(text: str) -> str:
    text = EMOTE_RE.sub(r"\1", text or "")
    # Solo caracteres que Montserrat puede dibujar (latín, latín extendido, cirílico)
    text = "".join(ch for ch in text if ord(ch) < 0x0530 or ch in "¡¿€")
    text = text.replace("{", "(").replace("}", ")").replace("\\", "/")
    return re.sub(r"\s+", " ", text).strip()


def _ass_color(hex_color: str, author: str) -> str:
    c = (hex_color or "").lstrip("#")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", c):
        idx = int(hashlib.md5(author.encode("utf-8")).hexdigest(), 16) % len(DEFAULT_COLORS)
        c = DEFAULT_COLORS[idx].lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    # Mezcla con blanco los colores demasiado oscuros para el fondo oscuro
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum < 140:
        a = (140 - lum) / (255 - lum)
        r, g, b = (int(v + (255 - v) * a) for v in (r, g, b))
    return f"&H00{b:02X}{g:02X}{r:02X}&"


@lru_cache(maxsize=8)
def _font(path: str, ass_size: int):
    from PIL import ImageFont

    probe = ImageFont.truetype(path, 100)
    asc, desc = probe.getmetrics()
    # En ASS el tamaño equivale a la altura de línea (ascendente + descendente), no al "em"
    em = ass_size * 100 / (asc + desc)
    return ImageFont.truetype(path, max(1, round(em)))


def _find_font(fonts_dir: Path, family: str) -> str | None:
    want = family.replace(" ", "-").lower()
    for f in fonts_dir.glob("*.ttf"):
        if f.stem.lower() == want:
            return str(f)
    any_ttf = sorted(fonts_dir.glob("*.ttf"))
    return str(any_ttf[0]) if any_ttf else None


def wrap_message(author: str, text: str, max_w: int, st: ChatStyle, fonts_dir: Path) -> list[tuple[str, str]]:
    """Devuelve líneas como [(parte_nombre, parte_texto)]; solo la primera lleva el nombre."""
    body_path = _find_font(fonts_dir, st.font)
    name_path = _find_font(fonts_dir, st.name_font) or body_path
    if body_path is None:  # sin fuentes: estimación grosera
        def width(s: str, bold: bool = False) -> float:
            return len(s) * st.size * 0.5
    else:
        fb, fn = _font(body_path, st.size), _font(name_path, st.size)

        def width(s: str, bold: bool = False) -> float:
            return (fn if bold else fb).getlength(s) * 1.03

    prefix = f"{author}: "
    lines: list[tuple[str, str]] = []
    cur_name, cur, cur_w = prefix, "", width(prefix, True)
    for word in text.split(" "):
        piece = word if not cur else " " + word
        pw = width(piece)
        if cur_w + pw <= max_w or (not cur and not lines and cur_w + pw <= max_w * 1.05):
            cur, cur_w = cur + piece, cur_w + pw
            continue
        if cur or cur_name:
            lines.append((cur_name, cur))
        cur_name, cur, cur_w = "", word, width(word)
        while cur_w > max_w and len(cur) > 1:  # palabra larguísima (spam): se corta
            cut = max(1, int(len(cur) * max_w / cur_w) - 1)
            lines.append(("", cur[:cut]))
            cur = cur[cut:]
            cur_w = width(cur)
    lines.append((cur_name, cur))
    return lines[:4]  # mensajes kilométricos se truncan


def select_messages(msgs: list[tuple], start: float, end: float, st: ChatStyle) -> list[tuple]:
    """Mensajes en tiempo relativo al clip, repartidos dentro de su segundo y con ritmo máximo:
    [(t, texto limpio, autor, color, mensaje original)]."""
    window = [m for m in msgs if start - st.history_s <= m[0] < end]
    by_sec: dict[int, list[tuple]] = {}
    for m in window:
        by_sec.setdefault(int(m[0]), []).append(m)
    spread = []
    for sec, group in sorted(by_sec.items()):
        n = len(group)
        for i, m in enumerate(group):
            t = float(m[0]) if float(m[0]) != sec else sec + i / n
            spread.append((t - start, m))
    out: list[tuple] = []
    last = -1e9
    for t, m in spread:
        text = clean_text(m[1])
        author = clean_text(m[2] if len(m) > 2 else "") or "anon"
        if not text or is_bot(author):
            continue
        if t - last < 1.0 / st.max_rate:
            continue
        last = t
        out.append((t, text, author, m[3] if len(m) > 3 else "", m))
    return out


def build_events(msgs: list[tuple], clip_start: float, clip_end: float, panel: Panel,
                 fonts_dir: Path, st: ChatStyle | None = None) -> tuple[dict[str, pysubs2.SSAStyle], list[pysubs2.SSAEvent]]:
    st = st or ChatStyle()
    duration = clip_end - clip_start
    sel = select_messages(msgs, clip_start, clip_end, st)
    style = pysubs2.SSAStyle(
        fontname=st.font, fontsize=st.size, bold=False,
        primarycolor=pysubs2.Color(240, 240, 245), outlinecolor=pysubs2.Color(0, 0, 0),
        backcolor=pysubs2.Color(0, 0, 0, 255), outline=0, shadow=0,
        alignment=pysubs2.Alignment.TOP_LEFT, marginl=0, marginr=0, marginv=0)
    styles = {"Chat": style}
    events: list[pysubs2.SSAEvent] = []
    if not sel:
        return styles, events

    max_w = panel.w - 2 * st.pad_x
    line_h = round(st.size * st.line_gap)
    blocks: list[tuple[float, list[str], int]] = []  # (t, líneas ASS, altura)
    for t, text, author, color, _m in sel:
        lines = []
        for name, body in wrap_message(author, text, max_w, st, fonts_dir):
            seg = ""
            if name:
                seg += (f"{{\\fn{st.name_font}\\c{_ass_color(color, author)}}}{name}"
                        f"{{\\fn{st.font}\\c&HF5F0F0&}}")
            lines.append(seg + body)
        blocks.append((t, lines, len(lines) * line_h + st.msg_gap))

    clip = f"\\clip({panel.x},{panel.y + 8},{panel.x + panel.w},{panel.y + panel.h})"
    x = panel.x + st.pad_x
    bottom = panel.y + panel.h - st.pad_y

    def emit(last: int, t0: float, t1: float, new_h: int) -> None:
        y = bottom
        for j in range(last, -1, -1):
            _, lines, h = blocks[j]
            y -= h
            if y + h < panel.y:
                break
            for li, txt in enumerate(lines):
                ly = y + li * line_h
                if new_h:
                    tag = f"\\move({x},{ly + new_h},{x},{ly},0,140)"
                    if j == last:
                        tag += "\\fad(160,0)"
                else:
                    tag = f"\\pos({x},{ly})"
                events.append(pysubs2.SSAEvent(start=int(t0 * 1000), end=int(t1 * 1000),
                                               style="Chat", text=f"{{{tag}{clip}}}{txt}"))

    live = [i for i, b in enumerate(blocks) if b[0] >= 0]
    first_live = live[0] if live else len(blocks)
    if first_live > 0:  # historial visible desde el principio
        t1 = blocks[first_live][0] if live else duration
        emit(first_live - 1, 0.0, min(t1, duration), 0)
    for k, i in enumerate(live):
        t0 = blocks[i][0]
        t1 = blocks[live[k + 1]][0] if k + 1 < len(live) else duration
        t1 = min(t1, duration)
        if t1 - t0 >= 0.02:
            emit(i, t0, t1, blocks[i][2])
    return styles, events


# ---------------------------------------------------------------- panel con emotes (Pillow)
# libass no dibuja imágenes: con emotes el panel se dibuja con Pillow (misma fuente, tamaños,
# colores y animación que la versión ASS) y se superpone como un video aparte.
CHAT_BG_RGB = (0x18, 0x18, 0x1B)
BODY_RGB = (240, 240, 245)
EMOTE_H = 1.15  # alto del emote en múltiplos del tamaño de letra


def _rgb(hex_color: str, author: str) -> tuple[int, int, int]:
    c = _ass_color(hex_color, author)  # &H00BBGGRR&
    return int(c[8:10], 16), int(c[6:8], 16), int(c[4:6], 16)


def layout_tokens(author: str, text: str, max_w: int, measure, emote_w) -> list[list[tuple]]:
    """Líneas de [(tipo, valor, ancho)] con tipo 'name' | 'text' | 'emote' (solo la 1.ª lleva nombre).
    `measure(str, negrita)` mide texto; `emote_w(palabra)` da el ancho del emote o None."""
    lines: list[list[tuple]] = []
    prefix = f"{author}: "
    cur: list[tuple] = [("name", prefix, measure(prefix, True))]
    cur_w = cur[0][2]
    space = measure(" ", False)
    for word in text.split(" "):
        if not word:
            continue
        ew = emote_w(word)
        tok = ("emote", word, ew) if ew else ("text", word, measure(word, False))
        lead = space if len(cur) > 1 or (cur and cur[0][0] != "name") else 0
        if cur_w + lead + tok[2] <= max_w or not cur:
            if lead:
                cur.append(("text", " ", lead))
            cur.append(tok)
            cur_w += lead + tok[2]
            continue
        lines.append(cur)
        cur, cur_w = [tok], tok[2]
    lines.append(cur)
    return lines[:4]


def _block_image(author: str, text: str, color: str, msg_emotes: dict, emote_map: dict, st: ChatStyle,
                 fonts_dir: Path, cache_dir: Path, width: int):
    """Imagen RGBA de un mensaje (sin fondo) y su altura en el panel (con el espacio entre mensajes)."""
    from PIL import Image, ImageDraw

    from . import emotes as emotes_mod

    body_path = _find_font(fonts_dir, st.font)
    name_path = _find_font(fonts_dir, st.name_font) or body_path
    fb, fn = _font(body_path, st.size), _font(name_path, st.size)
    eh = round(st.size * EMOTE_H)
    imgs: dict[str, object] = {}

    def emote_w(word: str):
        url = msg_emotes.get(word) or emote_map.get(word)
        if not url:
            return None
        im = emotes_mod.load_image(url, cache_dir)
        if im is None:
            return None
        w = max(1, round(im.width * eh / max(im.height, 1)))
        imgs[word] = im.resize((w, eh), Image.LANCZOS)
        return w

    def measure(s: str, bold: bool) -> float:
        return (fn if bold else fb).getlength(s)

    max_w = width - 2 * st.pad_x
    lines = layout_tokens(author, text, max_w, measure, emote_w)
    line_h = round(st.size * st.line_gap)
    h = len(lines) * line_h
    canvas = Image.new("RGBA", (width, h + st.msg_gap), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    name_rgb = _rgb(color, author)
    for li, toks in enumerate(lines):
        x, y = float(st.pad_x), li * line_h
        for kind, val, w in toks:
            if kind == "emote":
                canvas.alpha_composite(imgs[val], (int(x), y + (line_h - eh) // 2 - 2))
            else:
                d.text((x, y), val, font=fn if kind == "name" else fb,
                       fill=name_rgb if kind == "name" else BODY_RGB)
            x += w
    return canvas, h + st.msg_gap


def render_video(msgs: list[tuple], clip_start: float, clip_end: float, panel: Panel, fonts_dir: Path,
                 out: Path, ffmpeg: str, platform: str, emote_map: dict[str, str], cache_dir: Path,
                 st: ChatStyle | None = None, fps: int = 30) -> Path | None:
    """Video del panel de chat (panel.w × panel.h, opaco) con emotes como imagen. None si no hay
    mensajes o no hay fuentes (se usa entonces el panel ASS)."""
    import subprocess

    from PIL import Image

    from . import emotes as emotes_mod

    st = st or ChatStyle()
    if _find_font(fonts_dir, st.font) is None:
        return None
    sel = select_messages(msgs, clip_start, clip_end, st)
    if not sel:
        return None
    duration = clip_end - clip_start
    blocks = []  # (t, imagen, alto)
    for t, text, author, color, m in sel:
        img, h = _block_image(author, text, color, emotes_mod.message_emotes(platform, m), emote_map,
                              st, fonts_dir, cache_dir, panel.w)
        blocks.append((t, img, h))
    bottom = panel.h - st.pad_y
    top_clip = 8
    bg = Image.new("RGB", (panel.w, panel.h), CHAT_BG_RGB)

    def frame(tf: float) -> tuple[tuple, Image.Image | None]:
        last = max((i for i, b in enumerate(blocks) if b[0] <= tf), default=-1)
        if last < 0:
            return ("vacío",), None
        t0 = blocks[last][0]
        live = t0 >= 0
        p_move = min((tf - t0) / 0.14, 1.0) if live else 1.0
        p_fade = min((tf - t0) / 0.16, 1.0) if live else 1.0
        key = (last, round(p_move, 3), round(p_fade, 3))
        im = bg.copy()
        shift = round(blocks[last][2] * (1 - p_move))
        y = bottom + shift
        for j in range(last, -1, -1):
            _, bimg, h = blocks[j]
            y -= h
            if y + h < 0:
                break
            src = bimg
            if j == last and p_fade < 1:
                src = bimg.copy()
                src.putalpha(src.getchannel("A").point(lambda a: int(a * p_fade)))
            im.paste(src, (0, y), src)
        im.paste(CHAT_BG_RGB, (0, 0, panel.w, top_clip))
        return key, im

    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{panel.w}x{panel.h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
           "-pix_fmt", "yuv420p", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    prev_key, prev_bytes = None, bg.tobytes()
    try:
        for k in range(int(duration * fps) + fps // 2):
            key, im = frame(k / fps)
            if key != prev_key:
                prev_key, prev_bytes = key, (im.tobytes() if im is not None else bg.tobytes())
            proc.stdin.write(prev_bytes)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg (panel de chat) falló: {err[-500:]}")
    return out
