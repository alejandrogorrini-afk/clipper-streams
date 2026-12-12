"""Render vertical 9:16 con ffmpeg: layouts, subtítulos ASS y encoder por hardware."""

from __future__ import annotations

import logging
import shutil
from functools import lru_cache
from pathlib import Path

from .config import Settings

from dataclasses import dataclass

from .chatpanel import Panel
from .facecam import Rect
from .promo import BAR_H, Promo, drawbox
from .utils import CommandError, run

log = logging.getLogger(__name__)

SRC_W, SRC_H = 1920, 1080

CHAT_BG = "0x18181B"
CHAT_H = 540  # alto del panel de chat en cam-juego-chat
SPLIT_TOP_RATIO = 0.40
TV_Y, TV_ASPECT = 560, 6 / 5  # titulo-video: el video (recortado a 6:5, ~67 % del ancho) empieza aquí
TV_BG = "0x0E0E10"


@dataclass
class Geometry:
    """Dónde va cada cosa en el lienzo vertical (píxeles de salida)."""

    layout: str
    caption_y: int
    hook_y: int
    cam_h: int = 0
    game_y: int = 0
    game_h: int = 0
    chat: Panel | None = None
    promo_y: int | None = None  # barra del canal (promo.py); None = sin barra


FULLSCREEN_CAM_AREA = 0.35  # cámara que ocupa más que esto del frame = stream IRL / cámara completa


def choose_layout(requested: str, has_cam: bool, has_chat: bool) -> str:
    """Resuelve `auto` (y layouts imposibles) según lo que hay en este clip."""
    if requested == "auto":
        if has_cam:
            return "cam-juego-chat" if has_chat else "facecam-split"
        return "juego-chat" if has_chat else "blur-fit"
    if requested in ("cam-juego-chat", "facecam-split") and not has_cam:
        return "juego-chat" if has_chat and requested == "cam-juego-chat" else "blur-fit"
    if requested == "cam-juego-chat" and not has_chat:
        return "facecam-split"
    if requested == "juego-chat" and not has_chat:
        return "blur-fit"
    return requested


def geometry(layout: str, cam: Rect | None, W: int = 1080, H: int = 1920,
             promo: bool = False) -> Geometry:
    """`promo`: deja una franja de BAR_H px para la barra del canal entre la cámara y el
    juego (o encima del chat), quitándosela al gameplay."""
    bar = BAR_H if promo else 0
    if layout == "cam-juego-chat":
        aspect = (cam.w * SRC_W) / max(cam.h * SRC_H, 1) if cam else 1.5
        cam_h = _even(min(max(W / aspect, 560), 760))
        game_h = H - cam_h - CHAT_H - bar
        return Geometry(layout, caption_y=cam_h - 80, hook_y=110, cam_h=cam_h, game_y=cam_h + bar,
                        game_h=game_h, chat=Panel(0, cam_h + bar + game_h, W, CHAT_H),
                        promo_y=cam_h if promo else None)
    if layout == "facecam-split":
        top_h = _even(H * SPLIT_TOP_RATIO)
        return Geometry(layout, caption_y=top_h + bar + 92, hook_y=1750, cam_h=top_h,
                        game_y=top_h + bar, game_h=H - top_h - bar,
                        promo_y=top_h if promo else None)
    if layout == "juego-chat":
        chat_h = 640
        game_h = H - chat_h - bar
        return Geometry(layout, caption_y=game_h - 130, hook_y=150, game_y=0,
                        game_h=game_h, chat=Panel(0, H - chat_h, W, chat_h),
                        promo_y=game_h if promo else None)
    if layout == "titulo-video":
        vh = _even(W / TV_ASPECT)
        return Geometry(layout, caption_y=TV_Y + vh + (bar + 110 if promo else 110), hook_y=0,
                        game_y=TV_Y, game_h=vh, promo_y=TV_Y + vh if promo else None)
    if layout == "center-crop":
        return Geometry(layout, caption_y=1380, hook_y=300, promo_y=1580 if promo else None)
    fg_bottom = (H + _even(W * SRC_H / SRC_W)) // 2 - 120
    return Geometry("blur-fit", caption_y=1420, hook_y=420,
                    promo_y=fg_bottom if promo else None)


# ---------------------------------------------------------------- encoders
@lru_cache
def _available_encoders(ffmpeg: str) -> str:
    try:
        return run([ffmpeg, "-hide_banner", "-encoders"]).stdout
    except Exception:  # noqa: BLE001
        return ""


# Encoders de hardware que ya fallaron en esta sesión (ffmpeg los lista aunque no haya GPU).
_failed_encoders: set[str] = set()


def pick_encoder(s: Settings) -> str:
    if s.encoder != "auto":
        return s.encoder
    enc = _available_encoders(s.ffmpeg_bin)
    if s.is_windows and "h264_amf" in enc and "amf" not in _failed_encoders:
        return "amf"
    if "h264_videotoolbox" in enc and not s.is_windows and "videotoolbox" not in _failed_encoders:
        return "videotoolbox"
    if "h264_nvenc" in enc and "nvenc" not in _failed_encoders:
        return "nvenc"
    return "x264"


def encoder_args(kind: str, bitrate: str) -> list[str]:
    peak = f"{int(int(bitrate.rstrip('Mk')) * 1.5)}{bitrate[-1]}" if bitrate[-1] in "Mk" else bitrate
    if kind == "amf":
        return ["-c:v", "h264_amf", "-usage", "transcoding", "-quality", "quality",
                "-rc", "vbr_peak", "-b:v", bitrate, "-maxrate", peak, "-profile:v", "high"]
    if kind == "videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-b:v", bitrate, "-maxrate", peak,
                "-profile:v", "high"]
    if kind == "nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-b:v", bitrate,
                "-maxrate", peak]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", peak,
            "-bufsize", peak]


# ---------------------------------------------------------------- filtros
def _even(x: float) -> int:
    return int(round(x / 2) * 2)


def cam_crop(cam: Rect, face: Rect | None, aspect: float) -> tuple[int, int, int, int]:
    """Recorte (w, h, x, y) en píxeles fuente dentro del recuadro de la cámara, con el aspecto
    del panel y la cara centrada (un poco por encima del centro)."""
    inset = 0.025
    x0 = (cam.x + cam.w * inset) * SRC_W
    y0 = (cam.y + cam.h * inset) * SRC_H
    rw, rh = cam.w * (1 - 2 * inset) * SRC_W, cam.h * (1 - 2 * inset) * SRC_H
    fcx = (face.cx if face else cam.cx) * SRC_W
    fcy = (face.cy if face else cam.cy) * SRC_H
    if rw / rh > aspect:
        ch, cw = rh, rh * aspect
    else:
        cw, ch = rw, rw / aspect
    cx = min(max(fcx - cw / 2, x0), x0 + rw - cw)
    cy = min(max(fcy - ch * 0.45, y0), y0 + rh - ch)
    return _even(cw), _even(ch), int(cx), int(cy)


def game_crop(aspect: float, avoid: list[Rect]) -> tuple[int, int, int, int]:
    """Recorte del gameplay con el aspecto pedido, quitando la franja lateral donde están la
    cámara (y el chat recortado), si eso no achica demasiado la imagen."""
    fx0, fx1 = 0.0, 1.0
    for r in avoid:
        if r.x + r.w <= 0.42:
            fx0 = max(fx0, r.x + r.w + 0.004)
        elif r.x >= 0.58:
            fx1 = min(fx1, r.x - 0.004)
    def fit(a: float, b: float) -> tuple[float, float]:
        avail_w = (b - a) * SRC_W
        h = min(SRC_H, avail_w / aspect)
        return h * aspect, h
    w, h = fit(fx0, fx1)
    if h < 0.72 * SRC_H:  # quitar la franja costaría demasiado zoom: recorte central normal
        fx0, fx1 = 0.0, 1.0
        w, h = fit(0.0, 1.0)
    x = (fx0 + fx1) / 2 * SRC_W - w / 2
    y = (SRC_H - h) / 2
    return _even(w), _even(h), int(max(x, 0)), int(max(y, 0))


PAN_S = 0.8  # duración de un desplazamiento suave del recorte dentro de un plano


def track_expr(track: list[tuple[float, float, bool]], cw: int) -> str:
    """Expresión de ffmpeg (en función de `t`) para la x del recorte vertical que sigue la cara.
    `track`: [(t, centro_x 0-1, corte)]. En un corte salta; si no, se desliza en PAN_S segundos."""
    def x_of(cx: float) -> int:
        return int(min(max(cx * SRC_W - cw / 2, 0), SRC_W - cw))

    pts = sorted(track)
    expr = str(x_of(pts[-1][1]))
    for i in range(len(pts) - 1, 0, -1):
        t, cx, cut = pts[i]
        prev = x_of(pts[i - 1][1])
        cur = x_of(cx)
        if cut or prev == cur:
            seg = str(prev)
        else:  # se mantiene `prev` y en los últimos PAN_S s antes de t se desliza hasta `cur`
            t0 = max(t - PAN_S, pts[i - 1][0])
            seg = f"if(lt(t,{t0:.2f}),{prev},{prev}+({cur - prev})*(t-{t0:.2f})/{max(t - t0, 0.01):.2f})"
        expr = f"if(lt(t,{t:.2f}),{seg},{expr})"
    return expr.replace(",", "\\,")


def build_filter(geo: Geometry, cam: Rect | None, face: Rect | None, ass_name: str | None,
                 fonts_dir: str | None, chat_crop: Rect | None = None, duration: float = 60.0,
                 W: int = 1080, H: int = 1920, promo: Promo | None = None,
                 avatar: bool = False, chat_video: bool = False,
                 track: list[tuple[float, float, bool]] | None = None) -> str:
    """`avatar`: hay una segunda entrada ([1:v], PNG redondo) para la cabecera de titulo-video.
    `chat_video`: el panel de chat viene ya dibujado como video (con emotes) en la entrada
    siguiente; se superpone en geo.chat.
    `track`: centro del recorte por plano para `center-crop` (ver facecam.track)."""
    norm = (f"[0:v]scale={SRC_W}:{SRC_H}:force_original_aspect_ratio=decrease,"
            f"pad={SRC_W}:{SRC_H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30")
    layout = geo.layout
    if layout in ("cam-juego-chat", "facecam-split", "juego-chat"):
        parts: list[str] = []
        overlays: list[tuple[str, int, int]] = []
        n = 1 + (cam is not None and geo.cam_h > 0) + (chat_crop is not None and geo.chat is not None)
        labels = [f"s{i}" for i in range(n)]
        parts.append(f"{norm},split={n}" + "".join(f"[{l}]" for l in labels) if n > 1
                     else f"{norm}[s0]")
        li = 0
        if cam is not None and geo.cam_h > 0:
            cw, ch, cx, cy = cam_crop(cam, face, W / geo.cam_h)
            parts.append(f"[{labels[li]}]crop={cw}:{ch}:{cx}:{cy},scale={W}:{geo.cam_h}[cam]")
            overlays.append(("cam", 0, 0))
            li += 1
        avoid = [r for r in (cam, chat_crop) if r is not None]
        gw, gh, gx, gy = game_crop(W / geo.game_h, avoid)
        parts.append(f"[{labels[li]}]crop={gw}:{gh}:{gx}:{gy},scale={W}:{geo.game_h}[game]")
        overlays.append(("game", 0, geo.game_y))
        li += 1
        if chat_crop is not None and geo.chat is not None:
            p = geo.chat
            src_w, src_h = chat_crop.w * SRC_W, chat_crop.h * SRC_H
            scale = min(p.w / src_w, 2.6)
            out_w = _even(src_w * scale)
            need_h = (p.h - 24) / scale
            crop_h = min(src_h, need_h)  # se queda con la parte de abajo (mensajes nuevos)
            out_h = _even(crop_h * scale)
            cy = chat_crop.y * SRC_H + src_h - crop_h
            parts.append(f"[{labels[li]}]crop={_even(src_w)}:{_even(crop_h)}:"
                         f"{int(chat_crop.x * SRC_W)}:{int(cy)},scale={out_w}:{out_h}[chat]")
            overlays.append(("chat", (p.w - out_w) // 2, p.y + p.h - out_h - 12))
        if chat_video and geo.chat is not None:
            parts.append(f"[{1 + int(avatar)}:v]setsar=1[chatv]")
            overlays.append(("chatv", geo.chat.x, geo.chat.y))
        parts.append(f"color=c={CHAT_BG}:s={W}x{H}:r=30:d={duration + 1:.2f}[bg0]")
        prev = "bg0"
        for k, (name, ox, oy) in enumerate(overlays):
            out = f"bg{k + 1}"
            eof = ":eof_action=repeat" if name == "chatv" else ""
            parts.append(f"[{prev}][{name}]overlay={ox}:{oy}:shortest=1{eof}[{out}]")
            prev = out
        if geo.chat is not None and layout != "facecam-split":
            # línea de separación sobre el panel de chat
            parts.append(f"[{prev}]drawbox=x=0:y={geo.chat.y}:w={W}:h=6:color=0x9146FF@1:t=fill[v0]")
        else:
            parts.append(f"[{prev}]null[v0]")
        graph = ";".join(parts)
    elif layout == "center-crop":
        # Centrado en la cara si se conoce (cámara a pantalla completa / IRL), si no al medio.
        # Con `track` (videos editados) el centro cambia en cada plano.
        cw = _even(SRC_H * W / H)
        if track:
            x_expr = track_expr(track, cw)
        else:
            cx = int(face.cx * SRC_W) if face is not None else SRC_W // 2
            x_expr = str(min(max(cx - cw // 2, 0), SRC_W - cw))
        graph = f"{norm},crop={cw}:{SRC_H}:{x_expr}:0,scale={W}:{H}[v0]"
    elif layout == "titulo-video":
        # Fondo liso, cabecera (avatar + canal + título, en ASS) y el video en 4:3 al medio
        cw = _even(SRC_H * TV_ASPECT)
        graph = (f"{norm},crop={cw}:{SRC_H}:{(SRC_W - cw) // 2}:0,scale={W}:{geo.game_h}[fg];"
                 f"color=c={TV_BG}:s={W}x{H}:r=30:d={duration + 1:.2f}[bg];"
                 f"[bg][fg]overlay=0:{geo.game_y}:shortest=1[v1]")
        if avatar:
            from .header import AVATAR_X, AVATAR_Y
            graph += f";[v1][1:v]overlay={AVATAR_X}:{AVATAR_Y}:format=auto[v0]"
        else:
            graph += ";[v1]null[v0]"
    else:  # blur-fit
        fg_h = _even(W * SRC_H / SRC_W)
        graph = (f"{norm},split=2[a][b];"
                 f"[a]scale=-2:{H // 4},crop={W // 4}:{H // 4},boxblur=12:2,"
                 f"eq=brightness=-0.10:saturation=1.2,scale={W}:{H}[bg];"
                 f"[b]scale={W}:{fg_h}[fg];"
                 f"[bg][fg]overlay=0:(H-h)/2-120[v0]")
    if promo is not None and geo.promo_y is not None:
        graph += f";[v0]{drawbox(promo, geo.promo_y, W)}[vp]"
        v_in = "vp"
    else:
        v_in = "v0"
    if ass_name:
        fd = f":fontsdir={fonts_dir}" if fonts_dir else ""
        graph += f";[{v_in}]ass={ass_name}{fd},format=yuv420p[v]"
    else:
        graph += f";[{v_in}]format=yuv420p[v]"
    return graph


def render_clip(*, src: Path, out: Path, offset: float, duration: float, geo: Geometry,
                cam: Rect | None, face: Rect | None, ass_path: Path | None, s: Settings,
                chat_crop: Rect | None = None, promo: Promo | None = None,
                avatar: Path | None = None, chat_video: Path | None = None,
                track: list[tuple[float, float, bool]] | None = None) -> Path:
    """Renderiza `duration` segundos desde `offset` (segundos dentro de `src`)."""
    workdir = out.parent
    workdir.mkdir(parents=True, exist_ok=True)
    # ffmpeg se ejecuta con cwd = carpeta del clip y rutas relativas para evitar el
    # infierno de escapar rutas de Windows ("C\:/...") dentro del filtro `ass`.
    ass_name = None
    if ass_path:
        local_ass = workdir / "captions.ass"
        if ass_path.resolve() != local_ass.resolve():
            shutil.copy(ass_path, local_ass)
        ass_name = "captions.ass"
    fonts_dir = None
    if s.fonts_dir.exists():
        local_fonts = workdir / "fonts"
        if not local_fonts.exists():
            shutil.copytree(s.fonts_dir, local_fonts)
        fonts_dir = "fonts"

    use_avatar = avatar is not None and geo.layout == "titulo-video"
    graph = build_filter(geo, cam, face, ass_name, fonts_dir, chat_crop, duration,
                         s.out_width, s.out_height, promo, avatar=use_avatar,
                         chat_video=chat_video is not None and geo.chat is not None, track=track)
    extra_in = ["-loop", "1", "-i", avatar.resolve()] if use_avatar else []
    if chat_video is not None and geo.chat is not None:
        extra_in += ["-i", chat_video.resolve()]
    tmp_out = workdir / ("_tmp_" + out.name)
    kind = pick_encoder(s)
    for attempt_kind in [kind, "x264"] if kind != "x264" else ["x264"]:
        cmd = [s.ffmpeg_bin, "-y", "-v", "error", "-ss", f"{max(offset, 0):.3f}",
               "-i", src.resolve(), *extra_in, "-t", f"{duration:.3f}",
               "-filter_complex", graph, "-map", "[v]", "-map", "0:a:0?",
               *encoder_args(attempt_kind, s.video_bitrate),
               "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k",
               "-ar", "48000", "-movflags", "+faststart", tmp_out.name]
        try:
            run(cmd, cwd=workdir)
            break
        except CommandError as e:
            if attempt_kind == "x264":
                raise
            _failed_encoders.add(attempt_kind)
            log.warning("Encoder %s falló, reintentando con libx264: %s", attempt_kind,
                        str(e)[-300:])
    tmp_out.replace(out)
    return out


def make_thumbnail(video: Path, out: Path, t: float, s: Settings) -> Path:
    run([s.ffmpeg_bin, "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
         "-q:v", "3", out])
    return out
