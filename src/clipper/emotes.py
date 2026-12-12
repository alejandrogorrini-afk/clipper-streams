"""Emotes del chat como imágenes.

En los chats grandes casi todos los emotes son de terceros (7TV, BTTV, FFZ), no nativos de Twitch:
en el VOD de xQc los más usados eran OOOO, HUH, AURA, OMEGALUL... Se juntan por canal:

- Twitch: nativos (vienen en el mensaje, `emoteID`), 7TV, BTTV y FFZ del canal + globales.
- Kick: nativos (`[emote:id:nombre]` en el texto) y 7TV del canal + globales.
- YouTube: no (los emojis propios del canal no tienen API pública).

La lista por canal se guarda en `work/channels/emotes_<plataforma>_<canal>.json` (3 días) y cada imagen
en `work/channels/emotes/` (primer frame si es animada). Todo falla en silencio: sin red, el emote se
queda como texto.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import time
from pathlib import Path

import httpx

from .chat import TWITCH_CLIENT_ID, TWITCH_GQL

log = logging.getLogger(__name__)

CACHE_S = 3 * 24 * 3600
UA = {"User-Agent": "Mozilla/5.0"}
SEVENTV = ["https://api.7tv.app/v3", "https://7tv.io/v3"]
BTTV = "https://api.betterttv.net/3/cached"
KICK_TAG_RE = re.compile(r"\[emote:(\d+):([^\]]+)\]")


def twitch_native_url(emote_id: str) -> str:
    return f"https://static-cdn.jtvnw.net/emoticons/v2/{emote_id}/static/dark/2.0"


def kick_native_url(emote_id: str) -> str:
    return f"https://files.kick.com/emotes/{emote_id}/fullsize"


def message_emotes(platform: str, msg: tuple) -> dict[str, str]:
    """Emotes nativos de un mensaje: {nombre: url}. Twitch los trae en msg[4] ({nombre: id});
    Kick, dentro del texto como `[emote:id:nombre]`."""
    out: dict[str, str] = {}
    if platform == "kick":
        for eid, name in KICK_TAG_RE.findall(msg[1] or ""):
            out[name] = kick_native_url(eid)
    elif platform == "twitch" and len(msg) > 4 and isinstance(msg[4], dict):
        out = {name: twitch_native_url(str(eid)) for name, eid in msg[4].items()}
    return out


# ---------------------------------------------------------------- listas por canal
def _get_json(client: httpx.Client, url: str):
    r = client.get(url)
    r.raise_for_status()
    return r.json()


def _seventv_set(emotes: list) -> dict[str, str]:
    out = {}
    for e in emotes or []:
        host = (e.get("data") or {}).get("host") or {}
        files = host.get("files") or []
        if not host.get("url") or not files:
            continue
        f2 = next((f for f in files if f.get("name") == "2x.webp"), files[0])
        out[e.get("name")] = "https:" + host["url"] + "/" + (f2.get("static_name") or f2["name"])
    return out


def _seventv(client: httpx.Client, path: str) -> dict:
    for base in SEVENTV:
        try:
            return _get_json(client, f"{base}/{path}")
        except Exception as e:  # noqa: BLE001
            log.debug("7TV %s/%s: %s", base, path, e)
    return {}


def _bttv_list(items: list) -> dict[str, str]:
    return {e["code"]: f"https://cdn.betterttv.net/emote/{e['id']}/2x" for e in items or [] if e.get("code")}


def twitch_user_id(client: httpx.Client, login: str) -> str | None:
    r = client.post(TWITCH_GQL, headers={"Client-Id": TWITCH_CLIENT_ID},
                    json={"query": 'query($l:String!){user(login:$l){id}}', "variables": {"l": login}})
    r.raise_for_status()
    return ((r.json().get("data") or {}).get("user") or {}).get("id")


def _fetch_channel(platform: str, meta: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    with httpx.Client(headers=UA, timeout=20, follow_redirects=True) as c:
        def safe(fn):
            try:
                out.update(fn())
            except Exception as e:  # noqa: BLE001
                log.debug("Emotes: %s", e)

        # globales primero: los del canal ganan si se repite el nombre
        safe(lambda: _bttv_list(_get_json(c, f"{BTTV}/emotes/global")))
        safe(lambda: _seventv_set(_seventv(c, "emote-sets/global").get("emotes")))
        if platform == "twitch":
            login = str(meta.get("channel_handle") or meta.get("uploader") or "").lstrip("@").lower()
            uid = twitch_user_id(c, login) if login else None
            if uid:
                safe(lambda: {e["code"]: e["images"].get("2x") or e["images"]["1x"]
                              for e in _get_json(c, f"{BTTV}/frankerfacez/users/twitch/{uid}")})

                def bttv_user():
                    d = _get_json(c, f"{BTTV}/users/twitch/{uid}")
                    return _bttv_list((d.get("channelEmotes") or []) + (d.get("sharedEmotes") or []))
                safe(bttv_user)
                safe(lambda: _seventv_set((_seventv(c, f"users/twitch/{uid}").get("emote_set") or {}).get("emotes")))
        elif platform == "kick":
            slug = str(meta.get("uploader") or "")
            if slug:
                def kick_7tv():
                    from .kick import API, HEADERS
                    ch = httpx.get(f"{API}/v2/channels/{slug}", headers=HEADERS, timeout=20).json()
                    uid = ch.get("user_id") or (ch.get("user") or {}).get("id")
                    return _seventv_set((_seventv(c, f"users/kick/{uid}").get("emote_set") or {}).get("emotes"))
                safe(kick_7tv)
    return out


def channel_emotes(platform: str, meta: dict, cache_dir: Path) -> dict[str, str]:
    """{nombre: url de imagen} de los emotes de terceros del canal (y globales)."""
    if platform not in ("twitch", "kick"):
        return {}
    handle = re.sub(r"[^\w-]", "_", str(meta.get("channel_handle") or meta.get("uploader") or "canal"))[:60]
    path = cache_dir / f"emotes_{platform}_{handle.lower()}.json"
    if path.exists() and time.time() - path.stat().st_mtime < CACHE_S:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    found = _fetch_channel(platform, meta)
    if found:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    log.info("Emotes de %s/%s: %d", platform, handle, len(found))
    return found


# ---------------------------------------------------------------- imágenes
_MEM: dict[str, object] = {}


def load_image(url: str, cache_dir: Path):
    """Imagen RGBA (PIL) del emote, o None. Animados: primer frame."""
    from PIL import Image

    if url in _MEM:
        return _MEM[url]
    img = None
    path = cache_dir / "emotes" / (hashlib.sha1(url.encode()).hexdigest()[:20] + ".png")
    try:
        if path.exists():
            img = Image.open(path).convert("RGBA")
        else:
            r = httpx.get(url, headers=UA, timeout=15, follow_redirects=True)
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content))
            im.seek(0)
            img = im.convert("RGBA")
            path.parent.mkdir(parents=True, exist_ok=True)
            img.save(path)
    except Exception as e:  # noqa: BLE001
        log.debug("Emote %s: %s", url, e)
        img = None
    _MEM[url] = img
    return img
