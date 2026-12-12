"""Clips de directos que siguen en curso (Twitch, Kick y YouTube).

El pipeline trabaja sobre un VOD terminado. Para un directo se "congela" lo emitido hasta el
momento del pedido: se guarda la lista de segmentos HLS (tiempo, duración, URL) en
`work/<job>/live/*.json` y desde ahí se baja el audio completo y cada tramo de video, sin
esperar a que el stream termine (yt-dlp esperaría para siempre a los segmentos nuevos).

- Twitch: mientras se emite ya existe el VOD (`archiveVideo`, estado RECORDING) con todo lo
  emitido desde el inicio, y su chat se puede bajar igual que el de un VOD. Si el canal no guarda
  VODs, no hay forma de ir hacia atrás → error claro.
- Kick: el directo también tiene su VOD (`is_live: true`) con todo desde el inicio; el chat se
  pide por fecha como siempre.
- YouTube: la playlist HLS del directo solo trae la última hora, pero los segmentos llevan su número
  (`/sq/N/`) fuera de la firma: se pueden pedir los anteriores, hasta ~12 h hacia atrás (el DVR).
  Sin chat: YouTube no da el chat replay hasta que termina el directo (solo audio + LLM).

Rondas (`work/live/<plataforma>_<id>.json`): cada trabajo sobre el mismo directo anota hasta qué
segundo llegó y qué clips sacó. El siguiente solo busca momentos en lo nuevo (con un margen) y
no repite clips. Así, volver a pedir el mismo directo más tarde procesa solo lo nuevo.
"""

from __future__ import annotations

import logging
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx

from .config import Settings
from .utils import read_json, run, write_json

log = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0"}
OVERLAP_S = 120  # una ronda nueva vuelve a mirar los últimos 2 min de la anterior
TAIL_SKIP_S = 60  # lo último emitido aún no tiene la reacción del chat: se deja para la siguiente
YT_DVR_S = 12 * 3600  # YouTube guarda ~12 h de un directo
MAX_ROUNDS = 48


class LiveError(RuntimeError):
    """El link es de un canal/directo que no se puede clippear (no está en vivo, sin VODs...)."""


# ---------------------------------------------------------------- playlists HLS
def parse_m3u8(text: str, base_url: str) -> dict:
    """{"init": url|None, "segs": [[t, dur, url, init], ...], "ended": bool} con URLs absolutas.
    `init` de cada segmento: el EXT-X-MAP vigente (fMP4 de Twitch; puede cambiar a mitad)."""
    init, segs, t, dur = None, [], 0.0, None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#EXT-X-MAP:"):
            m = re.search(r'URI="([^"]+)"', line)
            if m:
                init = urljoin(base_url, m.group(1))
        elif line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",")[0])
        elif line and not line.startswith("#") and dur is not None:
            segs.append([round(t, 3), dur, urljoin(base_url, line), init])
            t += dur
            dur = None
    return {"init": segs[0][3] if segs else init, "segs": segs, "ended": "#EXT-X-ENDLIST" in text}


def parse_master(text: str, base_url: str) -> list[dict]:
    """Variantes de una playlist maestra: [{"height", "url", "audio_only"}]."""
    out, pending = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#EXT-X-STREAM-INF:"):
            m = re.search(r"RESOLUTION=\d+x(\d+)", line)
            codecs = re.search(r'CODECS="([^"]+)"', line)
            pending = {"height": int(m.group(1)) if m else 0,
                       "audio_only": bool(codecs) and "avc" not in codecs.group(1)
                       and "hvc" not in codecs.group(1) and "av01" not in codecs.group(1)}
        elif line and not line.startswith("#") and pending is not None:
            pending["url"] = urljoin(base_url, line)
            out.append(pending)
            pending = None
    return out


def pick_variant(variants: list[dict], max_height: int) -> dict:
    """La de más resolución que no pase `max_height` (o la más chica si todas la pasan)."""
    video = [v for v in variants if not v["audio_only"]] or variants
    fit = [v for v in video if v["height"] <= max_height]
    return max(fit, key=lambda v: v["height"]) if fit else min(video, key=lambda v: v["height"])


def _get(url: str, client: httpx.Client | None = None, tries: int = 4) -> httpx.Response:
    for attempt in range(tries):
        try:
            r = (client or httpx).get(url, headers=HEADERS, timeout=30, follow_redirects=True)
            if r.status_code < 500 and r.status_code != 429:
                return r
        except httpx.HTTPError:
            if attempt == tries - 1:
                raise
        time.sleep(1.5 * (attempt + 1))
    return r


def _playlist(url: str) -> dict:
    r = _get(url)
    r.raise_for_status()
    return parse_m3u8(r.text, url)


def slice_segments(pl: dict, start: float, end: float) -> list[list]:
    return [s for s in pl["segs"] if s[0] + s[1] > start and s[0] < end]


def duration_of(pl: dict) -> float:
    return round(pl["segs"][-1][0] + pl["segs"][-1][1], 3) if pl["segs"] else 0.0


# ---------------------------------------------------------------- detección por plataforma
TWITCH_GQL = "https://gql.twitch.tv/gql"
TWITCH_RESERVED = {"videos", "directory", "downloads", "jobs", "p", "search", "settings", "subscriptions",
                   "turbo", "wallet", "inventory", "drops", "friends", "messages", "following"}


def _twitch_gql(query: str) -> dict:
    from .chat import TWITCH_CLIENT_ID

    for attempt in range(4):
        try:
            r = httpx.post(TWITCH_GQL, json={"query": query}, timeout=20,
                           headers={"Client-Id": TWITCH_CLIENT_ID, **HEADERS})
            r.raise_for_status()
            break
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    data = r.json()
    if data.get("errors"):
        raise RuntimeError(str(data["errors"])[:300])
    return data.get("data") or {}


def twitch_channel(url: str) -> str | None:
    m = re.match(r"(?:https?://)?(?:www\.|m\.)?twitch\.tv/([A-Za-z0-9_]+)/?(?:\?.*)?$", url.strip())
    return m.group(1).lower() if m and m.group(1).lower() not in TWITCH_RESERVED else None


def _twitch(url: str, s: Settings) -> dict | None:
    m = re.search(r"twitch\.tv/videos/(\d+)", url)
    if m:
        vid = m.group(1)
        v = _twitch_gql(f'query {{ video(id: "{vid}") {{ status }} }}').get("video") or {}
        if v.get("status") != "RECORDING":
            return None  # VOD terminado: camino normal
    else:
        login = twitch_channel(url)
        if not login:
            return None
        u = _twitch_gql(f'query {{ user(login: "{login}") {{ stream {{ id archiveVideo {{ id }} }} }} }}')
        user = u.get("user")
        if user is None:
            raise LiveError(f"No existe el canal de Twitch «{login}»")
        stream = user.get("stream")
        if not stream:
            raise LiveError(f"{login} no está en directo. Para un stream que ya terminó, pega el link "
                            "del VOD (twitch.tv/videos/...)")
        if not stream.get("archiveVideo"):
            raise LiveError(f"{login} está en directo pero no guarda VODs: no se puede ir hacia atrás "
                            "en su stream (solo se podría grabar desde ahora)")
        vid = stream["archiveVideo"]["id"]
    vod_url = f"https://www.twitch.tv/videos/{vid}"
    import yt_dlp

    from .ingest import _base_opts, meta_from_info

    with yt_dlp.YoutubeDL(_base_opts(s)) as ydl:
        info = ydl.extract_info(vod_url, download=False)
    fmts = [f for f in info.get("formats") or [] if str(f.get("protocol", "")).startswith("m3u8")]
    if not fmts:
        raise LiveError("Twitch no devolvió la playlist del directo")
    audio_f = next((f for f in fmts if f.get("vcodec") == "none"), None) \
        or min(fmts, key=lambda f: f.get("height") or 0)
    variants = [{"height": f.get("height") or 0, "url": f["url"], "audio_only": f.get("vcodec") == "none"}
                for f in fmts]
    video = _playlist(pick_variant(variants, s.max_height)["url"])
    audio = _playlist(audio_f["url"])
    meta = meta_from_info(info, vod_url)
    try:  # título sin la fecha que agrega yt-dlp, y el juego (yt-dlp no lo trae en directo)
        g = _twitch_gql(f'query {{ video(id: "{vid}") {{ title game {{ name }} }} }}').get("video") or {}
        meta["title"] = g.get("title") or meta["title"]
        if (g.get("game") or {}).get("name"):
            meta["categories"] = [g["game"]["name"]]
    except Exception as e:  # noqa: BLE001
        log.debug("Sin título/juego de Twitch: %s", e)
    return _finish(meta, video, audio, separate_audio=False)


def _kick(url: str, s: Settings) -> dict | None:
    from . import kick

    api = kick.API
    m = kick.UUID_RE.search(url)
    if m:
        d = _get(f"{api}/v1/video/{m.group(0)}").json()
        if not (d.get("livestream") or {}).get("is_live"):
            return None
        uuid = m.group(0)
        slug = ((d.get("livestream") or {}).get("channel") or {}).get("slug") or "canal"
    else:
        mm = re.match(r"(?:https?://)?(?:www\.)?kick\.com/([A-Za-z0-9_-]+)/?(?:\?.*)?$", url.strip())
        if not mm:
            return None
        slug = mm.group(1).lower()
        r = _get(f"{api}/v2/channels/{slug}")
        if r.status_code == 404:
            raise LiveError(f"No existe el canal de Kick «{slug}»")
        r.raise_for_status()
        if not r.json().get("livestream"):
            raise LiveError(f"{slug} no está en directo. Para un stream que ya terminó, pega el link "
                            "del VOD (kick.com/<canal>/videos/...)")
        vids = _get(f"{api}/v2/channels/{slug}/videos").json()
        live = next((v for v in vids if v.get("is_live")), None)
        uuid = ((live or {}).get("video") or {}).get("uuid")
        if not uuid:
            raise LiveError(f"{slug} está en directo pero Kick no publica su VOD (¿tiene los VODs "
                            "desactivados?): no se puede ir hacia atrás en el stream")
    vod_url = f"https://kick.com/{slug}/videos/{uuid}"
    meta = kick.fetch_video(vod_url)
    master_url = meta.get("media_url")
    if not master_url:
        raise LiveError("Kick no devolvió la playlist del directo")
    variants = parse_master(_get(master_url).text, master_url)
    if not variants:
        raise LiveError("La playlist del directo de Kick vino vacía")
    video = _playlist(pick_variant(variants, s.max_height)["url"])
    # Kick no tiene pista solo-audio: para el audio basta la variante más liviana
    audio = _playlist(min(variants, key=lambda v: v["height"] or 10**6)["url"])
    meta["was_live"] = True
    return _finish(meta, video, audio, separate_audio=False)


# -- YouTube
_SQ_RE = re.compile(r"/sq/(\d+)/")


def _yt_sq_ok(template: str, sq: int) -> bool:
    try:
        r = httpx.get(_SQ_RE.sub(f"/sq/{sq}/", template), headers={**HEADERS, "Range": "bytes=0-99"},
                      timeout=20, follow_redirects=True)
        return r.status_code in (200, 206)
    except httpx.HTTPError:
        return False


def _yt_first_sq(template: str, last_sq: int, window_first: int, seg_dur: float) -> int:
    """Primer segmento que YouTube todavía guarda (búsqueda binaria: el DVR es de ~12 h)."""
    lo = max(0, last_sq - int(YT_DVR_S / seg_dur))
    if lo >= window_first or _yt_sq_ok(template, lo):
        return min(lo, window_first)
    hi = window_first  # hi disponible, lo no
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _yt_sq_ok(template, mid):
            hi = mid
        else:
            lo = mid
    return hi


def _yt_build(fmt_url: str, sq0: int | None = None, sq_last: int | None = None) -> tuple[dict, dict]:
    """Lista de segmentos de un formato HLS de un directo de YouTube desde `sq0` (o desde lo más
    viejo que haya) hasta `sq_last` (o lo último emitido)."""
    pl = _playlist(fmt_url)
    if not pl["segs"]:
        raise LiveError("YouTube devolvió la playlist del directo vacía")
    sqs = [int(_SQ_RE.search(sg[2]).group(1)) for sg in pl["segs"]]
    known = {sq: (sg[1], sg[2]) for sq, sg in zip(sqs, pl["segs"])}
    durs = [sg[1] for sg in pl["segs"]]
    seg_dur = max(set(durs), key=durs.count)
    template = pl["segs"][-1][2]
    last = sqs[-1] if sq_last is None else sq_last
    first = _yt_first_sq(template, last, sqs[0], seg_dur) if sq0 is None else sq0
    segs, t = [], 0.0
    for sq in range(first, last + 1):
        d, u = known.get(sq, (seg_dur, _SQ_RE.sub(f"/sq/{sq}/", template)))
        segs.append([round(t, 3), d, u])
        t += d
    return {"init": None, "segs": segs, "ended": True}, {"sq0": first, "sq_last": last, "seg_dur": seg_dur}


def _yt_formats(info: dict, max_height: int) -> tuple[dict, dict | None]:
    fmts = [f for f in info.get("formats") or [] if str(f.get("protocol", "")).startswith("m3u8")]
    audio = [f for f in fmts if f.get("vcodec") == "none"]
    video = [f for f in fmts if f.get("vcodec") != "none" and f.get("height")]
    if not video:
        raise LiveError("YouTube no devolvió formatos HLS para el directo")
    fit = [f for f in video if f["height"] <= max_height] or video
    v = max(fit, key=lambda f: (f["height"], f.get("tbr") or 0))
    a = max(audio, key=lambda f: f.get("abr") or f.get("tbr") or 0) if audio else None
    return v, a


def yt_info(url: str, s: Settings) -> dict:
    import yt_dlp

    from .ingest import _base_opts

    try:
        with yt_dlp.YoutubeDL(_base_opts(s)) as ydl:
            return ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as e:
        if "not currently live" in str(e):
            raise LiveError("El canal de YouTube no está en directo. Para un directo que ya terminó, "
                            "pega el link del video") from e
        raise


def _youtube(url: str, s: Settings, info: dict | None = None) -> dict | None:
    info = info or yt_info(url, s)
    if info.get("live_status") != "is_live":
        return None
    from .ingest import meta_from_info

    vf, af = _yt_formats(info, s.max_height)
    video, yv = _yt_build(vf["url"])
    audio, ya = (None, None)
    if af is not None:
        audio, ya = _yt_build(af["url"], yv["sq0"], yv["sq_last"])
    vod_url = f"https://www.youtube.com/watch?v={info['id']}"
    meta = meta_from_info(info, vod_url)
    meta["has_live_chat"] = False  # el chat del directo no tiene replay hasta que termina
    meta["was_live"] = True
    # Segundo 0 del análisis = primer segmento guardado; para los links ?t= se suma este desfase
    meta["time_offset"] = round(yv["sq0"] * yv["seg_dur"], 1)
    meta["live_yt"] = {"video_itag": vf["format_id"], "audio_itag": af["format_id"] if af else None,
                       **yv, "expire": _yt_expire(video)}
    meta["title"] = info.get("fulltitle") or meta["title"]  # sin la fecha que agrega yt-dlp
    return _finish(meta, video, audio, separate_audio=audio is not None)


def _yt_expire(pl: dict) -> float:
    m = re.search(r"/expire/(\d+)/", pl["segs"][0][2]) if pl["segs"] else None
    return float(m.group(1)) if m else 0.0


# ---------------------------------------------------------------- snapshot
def _finish(meta: dict, video: dict, audio: dict | None, separate_audio: bool) -> dict:
    """`audio`: playlist para bajar el audio completo (la más liviana). `separate_audio`: el video
    no trae audio (YouTube) y cada tramo se arma con las dos."""
    if not video["segs"]:
        raise LiveError("El directo todavía no tiene segmentos (¿acaba de empezar?)")
    dur = duration_of(video)
    meta.update({
        "duration": dur, "live": True, "was_live": True, "heatmap": [],
        "live_snapshot_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "live_separate_audio": separate_audio,
        "_live_playlists": {"video": video, "audio": audio},
    })
    return meta


def snapshot(url: str, platform: str, job_dir: Path, s: Settings, info: dict | None = None) -> dict | None:
    """Si `url` es un directo en curso (o el canal de alguien en directo), congela lo emitido y
    devuelve el meta del VOD; None si no es un directo (se sigue por el camino normal)."""
    fn = {"twitch": _twitch, "kick": _kick, "youtube": _youtube}.get(platform)
    if fn is None:
        return None
    meta = _youtube(url, s, info) if platform == "youtube" else fn(url, s)
    if meta is None:
        return None
    pls = meta.pop("_live_playlists")
    ldir = job_dir / "live"
    ldir.mkdir(parents=True, exist_ok=True)
    write_json(ldir / "video.json", pls["video"])
    if pls["audio"] is not None:
        write_json(ldir / "audio.json", pls["audio"])
    log.info("Directo en curso: se congela lo emitido hasta ahora (%.0f min, %d segmentos)",
             meta["duration"] / 60, len(pls["video"]["segs"]))
    return meta


def _load(job_dir: Path, kind: str) -> dict | None:
    p = job_dir / "live" / f"{kind}.json"
    return read_json(p) if p.exists() else None


def _refresh_youtube(meta: dict, job_dir: Path, s: Settings) -> None:
    """Las URLs de YouTube caducan a las ~6 h: si un trabajo se reanuda tarde se piden de nuevo
    (mismos segmentos, misma línea de tiempo)."""
    y = meta.get("live_yt")
    if not y or y.get("expire", 0) > time.time() + 900:
        return
    log.info("URLs del directo de YouTube por caducar: se renuevan")
    info = yt_info(meta["webpage_url"], s)
    fmts = {f["format_id"]: f for f in info.get("formats") or []}
    for kind, itag in (("video", y["video_itag"]), ("audio", y.get("audio_itag"))):
        if not itag:
            continue
        f = fmts.get(itag)
        if f is None or not str(f.get("protocol", "")).startswith("m3u8"):
            raise LiveError("YouTube ya no ofrece el formato del directo (¿terminó?); vuelve a pedir el "
                            "trabajo con el link del video")
        pl, _ = _yt_build(f["url"], y["sq0"], y["sq_last"])
        write_json(job_dir / "live" / f"{kind}.json", pl)
        y["expire"] = _yt_expire(pl)
    write_json(job_dir / "meta.json", meta)


# ---------------------------------------------------------------- descargas
def _fetch(client: httpx.Client, url: str) -> bytes:
    # Reintentos largos (~2 min en total): un corte de red o de DNS no debe tirar el trabajo
    for attempt in range(8):
        try:
            r = client.get(url, headers=HEADERS, timeout=40, follow_redirects=True)
            if r.status_code == 200:
                return r.content
            if r.status_code in (403, 404, 410) and attempt >= 2:
                raise RuntimeError(f"segmento no disponible (HTTP {r.status_code}): {url[:120]}")
        except httpx.HTTPError as e:
            log.debug("Segmento %s: %s (reintento %d)", url[-40:], e, attempt + 1)
        time.sleep(min(2.0 * (attempt + 1), 30))
    raise RuntimeError(f"no se pudo bajar el segmento {url[:120]}")


def download_segments(pl: dict, segs: list[list], out: Path, workers: int = 8) -> Path:
    """Baja `segs` en paralelo (en orden) y los concatena (con su init si es fMP4)."""
    tmp = out.with_suffix(out.suffix + ".part")
    written_init = None
    with httpx.Client() as client, tmp.open("wb") as f, ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(segs), 64):  # por bloques: memoria acotada
            block = segs[i:i + 64]
            for sg, data in zip(block, ex.map(lambda sg: _fetch(client, sg[2]), block)):
                init = sg[3] if len(sg) > 3 else pl.get("init")
                if init and init != written_init:
                    f.write(_fetch(client, init))
                    written_init = init
                f.write(data)
    tmp.replace(out)
    return out


def _ext(pl: dict) -> str:
    u = (pl.get("init") or (pl["segs"][0][2] if pl["segs"] else "")).split("?")[0].lower()
    return ".mp4" if pl.get("init") or u.endswith((".mp4", ".m4s")) else ".ts"


def download_audio(meta: dict, job_dir: Path, s: Settings) -> Path:
    from .ingest import AUDIO_SR

    wav = job_dir / "audio.wav"
    if wav.exists():
        return wav
    _refresh_youtube(meta, job_dir, s)
    pl = _load(job_dir, "audio") or _load(job_dir, "video")
    raw = job_dir / f"audio_raw{_ext(pl)}"
    log.info("Bajando el audio del directo (%d segmentos)…", len(pl["segs"]))
    download_segments(pl, pl["segs"], raw)
    tmp = job_dir / "audio.tmp.wav"
    run([s.ffmpeg_bin, "-y", "-v", "error", "-i", raw, "-vn", "-ac", "1", "-ar", str(AUDIO_SR),
         "-c:a", "pcm_s16le", tmp])
    tmp.replace(wav)
    raw.unlink(missing_ok=True)
    return wav


def download_section(meta: dict, job_dir: Path, start: float, end: float, out_path: Path,
                     s: Settings) -> Path:
    """Tramo [start, end] del directo congelado (empieza en el keyframe anterior a `start`;
    `align.section_true_start` corrige el desfase como con yt-dlp)."""
    if out_path.exists():
        return out_path
    _refresh_youtube(meta, job_dir, s)
    video, audio = _load(job_dir, "video"), _load(job_dir, "audio")
    vsegs = slice_segments(video, start, end)
    if not vsegs:
        raise RuntimeError(f"El tramo {start:.0f}-{end:.0f} está fuera de lo emitido")
    t0 = vsegs[0][0]
    tmpdir = out_path.parent / (out_path.stem + "_segs")
    tmpdir.mkdir(exist_ok=True)
    try:
        vraw = download_segments(video, vsegs, tmpdir / f"v{_ext(video)}")
        cmd: list[Any] = [s.ffmpeg_bin, "-y", "-v", "error", "-ss", f"{max(0.0, start - t0):.3f}", "-i", vraw]
        if meta.get("live_separate_audio") and audio is not None:  # YouTube: video y audio por separado
            asegs = slice_segments(audio, start, end)
            araw = download_segments(audio, asegs, tmpdir / f"a{_ext(audio)}")
            cmd += ["-ss", f"{max(0.0, start - asegs[0][0]):.3f}", "-i", araw, "-map", "0:v:0", "-map", "1:a:0"]
        cmd += ["-t", f"{end - start:.3f}", "-c", "copy", "-movflags", "+faststart", out_path]
        run(cmd)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return out_path


# ---------------------------------------------------------------- rondas
def stream_key(platform: str, meta: dict) -> str:
    return f"{platform}_{re.sub(r'[^A-Za-z0-9_-]', '', str(meta.get('id') or '').lstrip('v'))}"


def _registry_path(s: Settings, key: str) -> Path:
    return s.work_dir / "live" / f"{key}.json"


def _registry(s: Settings, key: str) -> dict:
    p = _registry_path(s, key)
    return read_json(p) if p.exists() else {}


def previous_coverage(s: Settings, platform: str, meta: dict, job_id: str) -> tuple[float, list[list[float]]]:
    """(hasta qué segundo llegaron las rondas anteriores, clips ya sacados) de este directo."""
    # `offset`: segundo del directo en que empezó cada ronda (YouTube con DVR de 12 h); el VOD
    # terminado empieza en 0, así que todo se pasa a la línea de tiempo de este trabajo.
    reg = _registry(s, stream_key(platform, meta))
    rounds = {k: v for k, v in (reg.get("rounds") or {}).items() if k != job_id}
    if not rounds:
        return 0.0, []
    off = float(meta.get("time_offset") or 0)
    until = max(r["until"] + r.get("offset", 0) - off for r in rounds.values())
    clips = [[a + r.get("offset", 0) - off, b + r.get("offset", 0) - off]
             for r in rounds.values() for a, b in r.get("clips", [])]
    return max(0.0, until), clips


def register_round(s: Settings, platform: str, meta: dict, job_id: str, clips: list[tuple[float, float]]) -> None:
    key = stream_key(platform, meta)
    reg = _registry(s, key)
    if not meta.get("live") and not reg:
        return  # VOD normal que nunca se siguió en vivo
    reg.setdefault("rounds", {})[job_id] = {
        "until": float(meta.get("duration") or 0), "offset": float(meta.get("time_offset") or 0),
        "clips": [[round(a, 2), round(b, 2)] for a, b in clips],
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "live": bool(meta.get("live"))}
    reg["vod_url"] = meta.get("webpage_url")
    reg["platform"] = platform
    write_json(_registry_path(s, key), reg)


def round_job_id(job_id: str, n: int) -> str:
    base = re.sub(r"-r\d+$", "", job_id)
    return f"{base}-r{n}"


def schedule_follow(s: Settings, platform: str, meta: dict, spec_dict: dict) -> str | None:
    """Tras una ronda en vivo, agenda la siguiente (para quien quiera pedirla cuando toca). Devuelve
    el job_id de la próxima ronda o None si no se sigue."""
    if not meta.get("live") or s.live_follow_min <= 0:
        return None
    key = stream_key(platform, meta)
    reg = _registry(s, key)
    n = len(reg.get("rounds") or {}) + 1
    if n > MAX_ROUNDS:
        log.info("Directo %s: tope de %d rondas; no se sigue más", key, MAX_ROUNDS)
        return None
    nxt = {**spec_dict, "url": meta.get("webpage_url") or spec_dict["url"],
           "job_id": round_job_id(spec_dict["job_id"], n)}
    reg["follow"] = {"next_at": time.time() + s.live_follow_min * 60, "spec": nxt}
    write_json(_registry_path(s, key), reg)
    return nxt["job_id"]


def due_follows(s: Settings) -> list[tuple[Path, dict]]:
    """Rondas agendadas cuya hora ya llegó: [(registro, spec)]. Se quitan del registro al pedirlas
    (la ronda siguiente se agenda al terminar esa, si el directo sigue)."""
    out = []
    d = s.work_dir / "live"
    if not d.exists():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            reg = read_json(p)
        except Exception:  # noqa: BLE001
            continue
        f = reg.get("follow")
        if f and f.get("next_at", 0) <= time.time():
            out.append((p, f["spec"]))
    return out


def clear_follow(path: Path) -> None:
    reg = read_json(path)
    reg.pop("follow", None)
    write_json(path, reg)
