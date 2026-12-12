"""Ubicación de la facecam en el frame (coordenadas normalizadas 0-1).

Detección automática (por clip, porque algunos streamers mueven la cámara según la escena):
1. Se toman ~12 frames del tramo y se detectan caras con YuNet (OpenCV; fallback Haar).
2. La cara del streamer es la que aparece en el MISMO sitio en casi todos los frames
   (las caras del gameplay se mueven).
3. El recuadro de la cámara se busca como el rectángulo alrededor de esa cara cuyos 4 bordes
   son bordes "persistentes" (presentes en casi todos los frames): el marco del overlay no se
   mueve, el gameplay sí. Los lados pegados al borde de la pantalla cuentan como bordes.

Valores de la opción `facecam`:
- `auto`: detección automática.
- `sup-izq`, `med-der`, ...: detección limitada a esa zona; si falla, rectángulo típico de la zona.
- `x,y,w,h` en % del frame (p. ej. `0,15,19,14`): coordenadas exactas, sin detección.
- `ninguna`: sin cámara.

Varias cámaras en pantalla (p. ej. el streamer + un invitado): se elige la del STREAMER por
reconocimiento facial (SFace de OpenCV). El streamer aparece en casi todos los clips del VOD y el
invitado solo en algunos; además la cara se guarda por canal (work/channels/) para los VODs siguientes.
"""

from __future__ import annotations

import itertools
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings

log = logging.getLogger(__name__)

PRESETS = ["sup-izq", "sup-der", "med-izq", "med-der", "inf-izq", "inf-der"]
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
             "face_recognition_sface_2021dec.onnx")
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
SAME_PERSON = 0.40  # similitud coseno SFace (OpenCV recomienda 0.363)
AW, AH = 960, 540  # resolución de análisis


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    def clamp(self) -> "Rect":
        w, h = min(max(self.w, 0.01), 1.0), min(max(self.h, 0.01), 1.0)
        return Rect(min(max(self.x, 0.0), 1 - w), min(max(self.y, 0.0), 1 - h), w, h)

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def to_pct(self) -> str:
        return ",".join(f"{v * 100:.1f}".rstrip("0").rstrip(".") for v in (self.x, self.y, self.w, self.h))


# Rectángulo típico de una facecam en un stream 1080p (~24% del ancho)
CORNERS: dict[str, Rect] = {
    "sup-izq": Rect(0.0, 0.0, 0.24, 0.30),
    "sup-der": Rect(0.76, 0.0, 0.24, 0.30),
    "med-izq": Rect(0.0, 0.35, 0.24, 0.30),
    "med-der": Rect(0.76, 0.35, 0.24, 0.30),
    "inf-izq": Rect(0.0, 0.70, 0.24, 0.30),
    "inf-der": Rect(0.76, 0.70, 0.24, 0.30),
}
# Zona donde debe estar el centro de la cara para cada preset
ZONES: dict[str, Rect] = {
    "sup-izq": Rect(0.0, 0.0, 0.45, 0.45),
    "sup-der": Rect(0.55, 0.0, 0.45, 0.45),
    "med-izq": Rect(0.0, 0.2, 0.45, 0.6),
    "med-der": Rect(0.55, 0.2, 0.45, 0.6),
    "inf-izq": Rect(0.0, 0.55, 0.45, 0.45),
    "inf-der": Rect(0.55, 0.55, 0.45, 0.45),
}

_COORDS_RE = re.compile(r"^\s*-?\d+(\.\d+)?\s*([,;]\s*-?\d+(\.\d+)?\s*){3}$")


def parse_rect(value: str) -> Rect | None:
    """'x,y,w,h' en % (0-100) → Rect normalizado. Acepta ';' y coma decimal con ';'."""
    v = value.strip()
    if ";" in v:
        v = v.replace(",", ".").replace(";", ",")
    if not _COORDS_RE.match(v):
        return None
    x, y, w, h = (float(p) for p in v.split(","))
    if w <= 0 or h <= 0:
        return None
    if max(x + w, y + h) > 1.5:  # porcentajes
        x, y, w, h = x / 100, y / 100, w / 100, h / 100
    return Rect(x, y, w, h).clamp()


def is_valid_spec(value: str) -> bool:
    return value in ("auto", "ninguna", *PRESETS) or parse_rect(value) is not None


# ---------------------------------------------------------------- detección
@dataclass
class Detection:
    cam: Rect
    face: Rect
    exact: bool  # True si se encontró el marco real (no un rectángulo estimado)
    emb: Any = None  # huella de la cara (vector SFace normalizado) o None


def _grab_frames(video: Path, times: list[float], s: Settings):
    import numpy as np

    out = []
    for t in times:
        p = subprocess.run([str(s.ffmpeg_bin), "-v", "error", "-ss", f"{max(t, 0):.2f}", "-i", str(video),
                            "-frames:v", "1", "-vf",
                            f"scale={AW}:{AH}:force_original_aspect_ratio=decrease,"
                            f"pad={AW}:{AH}:(ow-iw)/2:(oh-ih)/2",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
        if len(p.stdout) == AW * AH * 3:
            out.append(np.frombuffer(p.stdout, np.uint8).reshape(AH, AW, 3).copy())
    return out


def _faces(imgs, s: Settings) -> list[tuple]:
    """[(frame, cx, cy, w, h, fila_yunet|None)] en píxeles de análisis."""
    import cv2

    model = s.models_dir / YUNET_FILE
    res = []
    if model.exists() and hasattr(cv2, "FaceDetectorYN"):
        det = cv2.FaceDetectorYN.create(str(model), "", (AW, AH), 0.6)
        for k, im in enumerate(imgs):
            _, f = det.detect(im)
            for row in (f if f is not None else []):
                x, y, w, h = (float(v) for v in row[:4])
                res.append((k, x + w / 2, y + h / 2, w, h, row))
        return res
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    for k, im in enumerate(imgs):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for x, y, w, h in cascade.detectMultiScale(gray, 1.1, 6, minSize=(24, 24)):
            res.append((k, x + w / 2, y + h / 2, float(w), float(h), None))
    return res


def _face_clusters(faces, n_frames: int, zone: Rect | None) -> list[tuple]:
    """Caras quietas (mismo sitio en la mayoría de frames), de más a menos frecuente:
    [(cx, cy, w, h, miembros)]. Puede haber varias: la del streamer y la de un invitado o
    alguien en un vídeo que está viendo."""
    import numpy as np

    if zone is not None:
        faces = [f for f in faces if zone.x <= f[1] / AW <= zone.x + zone.w
                 and zone.y <= f[2] / AH <= zone.y + zone.h]
    remaining = list(faces)
    clusters = []
    while remaining:
        best, best_hits = None, 0
        for _, cx, cy, w, h, _row in remaining:
            members = [f for f in remaining if abs(f[1] - cx) < max(0.6 * w, 0.03 * AW)
                       and abs(f[2] - cy) < max(0.6 * h, 0.04 * AH)]
            hits = len({m[0] for m in members})
            if hits > best_hits:
                best, best_hits = members, hits
        if not best or best_hits < max(3, 0.5 * n_frames):
            break
        clusters.append((*(float(np.median([m[i] for m in best])) for i in (1, 2, 3, 4)), best))
        remaining = [f for f in remaining if f not in best]
    return clusters


STATIC_FACE = 4.0  # cambio medio (niveles de gris) por debajo del cual la cara es una imagen fija
LIVE_FACE = 8.0  # por encima: cara real (habla, parpadea, se mueve)


def _face_motion(imgs, cx: float, cy: float, w: float, h: float, members) -> float:
    """Cuánto cambia la cara entre frames (diferencia absoluta media en gris, 0-255).

    Una persona real cambia siempre algo; una cara impresa en el fondo o en un green screen
    (p. ej. Trevor y Michael detrás de nikolarn) queda casi idéntica: medido ~1-3
    frente a 18-35 del streamer."""
    import cv2
    import numpy as np

    x0, y0 = max(int(cx - w / 2), 0), max(int(cy - h / 2), 0)
    x1, y1 = min(int(cx + w / 2), AW), min(int(cy + h / 2), AH)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return LIVE_FACE
    frames = sorted({m[0] for m in members})
    crops = [cv2.cvtColor(imgs[k][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) for k in frames]
    if len(crops) < 2:
        return LIVE_FACE
    return float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(crops, crops[1:])]))


def _drop_static_faces(imgs, clusters: list[tuple]) -> list[tuple]:
    """Quita las caras fijas (imágenes) si hay al menos una cara viva. Si todas parecen fijas
    no se quita nada (mejor una cámara dudosa que ninguna)."""
    motion = [_face_motion(imgs, *c) for c in clusters]
    if not any(m >= LIVE_FACE for m in motion):
        return clusters
    kept = [c for c, m in zip(clusters, motion) if m >= STATIC_FACE]
    if len(kept) < len(clusters):
        log.info("Facecam: %d caras fijas descartadas (fondo / green screen)", len(clusters) - len(kept))
    return kept


def _persistent_edges(imgs, thr: float = 40.0):
    import cv2
    import numpy as np

    gx = np.zeros((AH, AW), np.float32)
    gy = np.zeros((AH, AW), np.float32)
    for im in imgs:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx += np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) > thr
        gy += np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) > thr
    return gx / len(imgs), gy / len(imgs)


def _frame_box(px, py, cx, cy, fw, fh, thr: float = 0.55):
    """Rectángulo alrededor de la cara cuyos 4 lados son bordes persistentes."""
    import cv2
    import numpy as np

    Pv = cv2.dilate((px > thr).astype(np.uint8), np.ones((1, 3), np.uint8)).astype(np.float32)
    Ph = cv2.dilate((py > thr).astype(np.uint8), np.ones((3, 1), np.uint8)).astype(np.float32)
    cum_v = np.vstack([np.zeros((1, AW), np.float32), np.cumsum(Pv, 0)])
    cum_h = np.hstack([np.zeros((AH, 1), np.float32), np.cumsum(Ph, 1)])

    def vcov(c: int, a: int, b: int) -> float:
        if c <= 1 or c >= AW - 2:
            return 1.0
        return float(cum_v[b, c] - cum_v[a, c]) / max(b - a, 1)

    def hcov(r: int, a: int, b: int) -> float:
        if r <= 1 or r >= AH - 2:
            return 1.0
        return float(cum_h[r, b] - cum_h[r, a]) / max(b - a, 1)

    ya, yb = int(max(cy - 0.8 * fh, 0)), int(min(cy + 0.8 * fh, AH))
    xa, xb = int(max(cx - 0.8 * fw, 0)), int(min(cx + 0.8 * fw, AW))
    # Cuánto más grande que la cara puede ser la cámara. Streamers sentados lejos de la cámara
    # (nikolarn: cara de ~16 px en una cámara de ~230 px) necesitan ~15 caras de ancho.
    kw, kh = 9, 8
    lefts = [0] + [c for c in range(int(max(2, cx - kw * fw)), int(cx - 0.7 * fw)) if vcov(c, ya, yb) > 0.7]
    rights = [AW] + [c for c in range(int(cx + 0.7 * fw), int(min(AW - 2, cx + kw * fw))) if vcov(c, ya, yb) > 0.7]
    tops = [0] + [r for r in range(int(max(2, cy - kh * fh)), int(cy - 0.7 * fh)) if hcov(r, xa, xb) > 0.7]
    bots = [AH] + [r for r in range(int(cy + 0.7 * fh), int(min(AH - 2, cy + kh * fh))) if hcov(r, xa, xb) > 0.7]
    best, best_score = None, 0.0
    for l, r in itertools.product(lefts, rights):
        w = r - l
        if not (2.2 * fw <= w <= 2 * kw * fw):
            continue
        for t, b in itertools.product(tops, bots):
            h = b - t
            if not (1.6 * fh <= h <= 1.6 * kh * fh) or not (0.6 <= w / h <= 2.4):
                continue
            covs = (vcov(l, t, b), vcov(r, t, b), hcov(t, l, r), hcov(b, l, r))
            if min(covs) < 0.6:
                continue
            real = sum(1 for v, e in zip((l, r, t, b), (0, AW, 0, AH)) if v != e)
            if real < 2:  # al menos dos lados deben ser un marco real
                continue
            score = sum(covs) / 4 + 0.02 * real
            if score > best_score:
                best, best_score = (l, t, r, b), score
    return best


def _embedding(imgs, members, s: Settings):
    """Huella media de una cara (hasta 4 apariciones), o None sin modelo / sin landmarks."""
    import cv2
    import numpy as np

    model = s.models_dir / SFACE_FILE
    rows = [m for m in members if m[5] is not None]
    if not rows or not model.exists() or not hasattr(cv2, "FaceRecognizerSF"):
        return None
    rec = cv2.FaceRecognizerSF.create(str(model), "")
    feats = []
    for k, *_rest, row in sorted(rows, key=lambda m: -m[3] * m[4])[:4]:
        try:
            feats.append(rec.feature(rec.alignCrop(imgs[k], row)).flatten())
        except cv2.error:
            continue
    if not feats:
        return None
    v = np.mean([f / (np.linalg.norm(f) + 1e-9) for f in feats], axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def detect_all(video: Path, s: Settings, times: list[float], zone: Rect | None = None) -> list[Detection]:
    """Todas las cámaras posibles del tramo, en orden de preferencia (sin saber quién es quién):
    primero las caras dentro de un recuadro de overlay, luego las estimadas (la más pequeña y
    cercana a un borde primero)."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        log.warning("OpenCV no está instalado: no se puede detectar la facecam")
        return []
    imgs = _grab_frames(video, times, s)
    if len(imgs) < 4:
        return []
    clusters = _drop_static_faces(imgs, _face_clusters(_faces(imgs, s), len(imgs), zone))
    if not clusters:
        return []
    px, py = _persistent_edges(imgs)
    framed, estimated = [], []
    for cx, cy, fw, fh, members in clusters:
        face_r = Rect((cx - fw / 2) / AW, (cy - fh / 2) / AH, fw / AW, fh / AH).clamp()
        emb = _embedding(imgs, members, s)
        box = _frame_box(px, py, cx, cy, fw, fh)
        if box:
            l, t, r, b = box
            framed.append(Detection(Rect(l / AW, t / AH, (r - l) / AW, (b - t) / AH).clamp(), face_r, True, emb))
        else:
            w, h = 4.2 * fw / AW, 3.0 * fh / AH
            est = Rect(cx / AW - w / 2, cy / AH - h * 0.45, w, h).clamp()
            key = fw * fh * (0.5 + min(cx, AW - cx) / AW)
            estimated.append((key, Detection(est, face_r, False, emb)))
    return framed + [d for _, d in sorted(estimated, key=lambda e: e[0])]


def detect(video: Path, s: Settings, times: list[float], zone: Rect | None = None) -> Detection | None:
    found = detect_all(video, s, times, zone)
    return found[0] if found else None


# ---------------------------------------------------------------- seguimiento por plano
SCENE_THR = 0.30  # puntuación `scene` de ffmpeg a partir de la cual hay un corte de plano
MISSED_CUT_THR = 0.10  # puntuación mínima para aceptar un corte "escondido" (ver plan_track)
TRACK_STEP = 1.5  # segundos entre muestras de cara dentro de un plano
TRACK_DEADZONE = 0.04  # cambios de centro menores que esto (fracción del ancho) no mueven el recorte
TRACK_JUMP = 0.22  # más que esto entre dos muestras no es la misma cara moviéndose: corte u otra cara
TRACK_MIN_FACE = 0.03  # caras más pequeñas (fracción del ancho) se ignoran (fondo, pósters)
_PTS_RE = re.compile(r"pts_time:\s*([0-9.]+)")
_SCORE_RE = re.compile(r"lavfi\.scene_score=([0-9.]+)")


def scene_scores(video: Path, s: Settings, offset: float, duration: float) -> list[tuple[float, float]]:
    """[(t desde `offset`, puntuación de cambio de escena 0-1)] de cada frame (filtro `scene`)."""
    p = subprocess.run([str(s.ffmpeg_bin), "-hide_banner", "-ss", f"{max(offset, 0):.3f}", "-i", str(video),
                        "-t", f"{duration:.3f}", "-an", "-vf",
                        "scale=320:-2,select='gte(scene,0)',metadata=print:key=lavfi.scene_score",
                        "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out, t = [], None
    for line in p.stderr.splitlines():
        m = _PTS_RE.search(line)
        if m:
            t = float(m.group(1))
            continue
        m = _SCORE_RE.search(line)
        if m and t is not None:
            out.append((t, float(m.group(1))))
            t = None
    return out


def shot_cuts(scores: list[tuple[float, float]], duration: float) -> list[float]:
    cuts: list[float] = []
    for t, sc in scores:
        if sc >= SCENE_THR and 0.3 < t < duration - 0.3 and (not cuts or t - cuts[-1] >= 0.5):
            cuts.append(t)
    return cuts


def plan_track(shots: list[tuple[float, float]], samples: dict[float, list[tuple[float, float]]],
               cut_between=None) -> list[tuple[float, float, bool]]:
    """Puntos de recorte [(t, centro_x 0-1, corte)] a partir de los planos y las caras muestreadas.

    `samples`: {t: [(centro_x, área)]} caras de cada muestra. `cut_between(a, b)`: instante del
    cambio de escena más fuerte entre a y b, o None (para cortes que el umbral no vio).
    - Al empezar cada plano se toma la cara más grande y el recorte salta (corte=True): el salto
      coincide con el corte y no se nota.
    - Dentro del plano se sigue la cara MÁS CERCANA a la anterior (no se salta a otra persona o a
      una cara pintada), deslizándose suave e ignorando cambios pequeños (zona muerta).
    - Si solo hay caras lejos, probablemente hubo un corte no detectado: se salta ahí, si se encuentra.
    - Un plano sin ninguna cara va al centro."""
    pts: list[tuple[float, float, bool]] = []
    for a, b in shots:
        ts = sorted(t for t in samples if a <= t < b)
        cur: float | None = None
        prev_t = a
        for t in ts:
            faces = samples[t]
            if not faces:
                continue
            biggest = max(faces, key=lambda f: f[1])[0]
            if cur is None:
                cur = biggest
                pts.append((a, cur, True))
            else:
                near = min((f[0] for f in faces), key=lambda x: abs(x - cur))
                if abs(near - cur) < TRACK_DEADZONE:
                    pass
                elif abs(near - cur) <= TRACK_JUMP:
                    cur = near
                    pts.append((t, cur, False))
                else:
                    tc = cut_between(prev_t, t) if cut_between else None
                    if tc is not None:
                        cur = biggest
                        pts.append((tc, cur, True))
            prev_t = t
        if cur is None:
            pts.append((a, 0.5, True))
    return pts


def track(video: Path, s: Settings, offset: float, duration: float) -> list[tuple[float, float, bool]]:
    """Centro del recorte vertical a lo largo del clip (videos editados con varios planos).
    Devuelve [] si no hay OpenCV o no se encontró ninguna cara (el render usa el recorte fijo)."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return []
    scores = scene_scores(video, s, offset, duration)
    edges = [0.0, *shot_cuts(scores, duration), duration]
    shots = [(a, b) for a, b in zip(edges, edges[1:]) if b - a > 0.05]
    times: list[float] = []
    for a, b in shots:
        n = max(1, int((b - a) // TRACK_STEP))
        times += [a + (b - a) * (k + 0.5) / n for k in range(n)]
    imgs = _grab_frames(video, [offset + t for t in times], s)
    if len(imgs) != len(times):
        return []
    samples: dict[float, list[tuple[float, float]]] = {t: [] for t in times}
    for k, cx, _cy, w, h, _row in _faces(imgs, s):
        if w / AW >= TRACK_MIN_FACE:
            samples[times[k]].append((cx / AW, w * h))
    if not any(samples.values()):
        return []

    def cut_between(a: float, b: float) -> float | None:
        inside = [(sc, t) for t, sc in scores if a < t < b]
        best = max(inside, default=None)
        return best[1] if best and best[0] >= MISSED_CUT_THR else None

    pts = plan_track(shots, samples, cut_between)
    log.info("Recorte por plano: %d planos, %d puntos de recorte", len(shots), len(pts))
    return pts


# ---------------------------------------------------------------- ¿cuál es el streamer?
def _sim(a, b) -> float:
    import numpy as np

    return float(np.dot(a, b)) if a is not None and b is not None else -1.0


def pick_streamer(per_clip: list[list[Detection]], reference=None) -> tuple[list[Detection | None], Any]:
    """Elige en cada clip la cámara del streamer.

    Agrupa las caras de todos los clips por identidad; el streamer es la identidad que coincide
    con la cara guardada del canal (`reference`) o, si no hay, la que aparece en más clips.
    En clips donde no aparece, se usa la primera candidata (comportamiento por defecto).
    Devuelve (elección por clip, huella del streamer o None)."""
    import numpy as np

    ids: list[dict] = []  # {"emb": vector medio, "clips": set}
    for ci, cands in enumerate(per_clip):
        for d in cands:
            if d.emb is None:
                continue
            best = max(ids, key=lambda g: _sim(g["emb"], d.emb), default=None)
            if best is not None and _sim(best["emb"], d.emb) >= SAME_PERSON:
                n = len(best["members"])
                v = best["emb"] * n + d.emb
                best["emb"] = v / (np.linalg.norm(v) + 1e-9)
                best["members"].append(d)
                best["clips"].add(ci)
            else:
                ids.append({"emb": d.emb, "members": [d], "clips": {ci}})
    streamer = None
    if reference is not None:
        match = max(ids, key=lambda g: _sim(g["emb"], reference), default=None)
        if match is not None and _sim(match["emb"], reference) >= SAME_PERSON:
            streamer = match
    if streamer is None and ids:
        ranked = sorted(ids, key=lambda g: len(g["clips"]), reverse=True)
        # Solo hay certeza si una identidad aparece en más clips que cualquier otra
        if len(ranked) == 1 or len(ranked[0]["clips"]) > len(ranked[1]["clips"]):
            streamer = ranked[0]
    chosen: list[Detection | None] = []
    for cands in per_clip:
        pick = None
        if streamer is not None:
            mine = [d for d in cands if d.emb is not None and _sim(d.emb, streamer["emb"]) >= SAME_PERSON]
            pick = mine[0] if mine else None
        chosen.append(pick or (cands[0] if cands else None))
    return chosen, (streamer["emb"] if streamer is not None else None)


def resolve_all(spec_value: str, video: Path | None, s: Settings, times: list[float]) -> list[Detection]:
    """Traduce el valor de la columna `facecam` a las cámaras candidatas de este clip
    (la elección final entre varias la hace `pick_streamer`)."""
    v = (spec_value or "auto").strip()
    if v == "ninguna":
        return []
    manual = parse_rect(v)
    if manual is not None:
        return [Detection(manual, manual, True)]
    zone = ZONES.get(v)
    found: list[Detection] = []
    if video is not None:
        try:
            found = detect_all(video, s, times, zone)
        except Exception as e:  # noqa: BLE001
            log.warning("Fallo detectando la facecam: %s", e)
    if found:
        log.info("Facecam: %s", "; ".join(f"{'detectada' if d.exact else 'estimada'} {d.cam.to_pct()}"
                                          for d in found))
        return found
    if v in CORNERS:
        c = CORNERS[v]
        return [Detection(c, c, False)]
    return []


def resolve(spec_value: str, video: Path | None, s: Settings, times: list[float]) -> Detection | None:
    found = resolve_all(spec_value, video, s, times)
    return found[0] if found else None


# ---------------------------------------------------------------- cara del canal (persistente)
def load_reference(path: Path):
    import numpy as np

    try:
        return np.load(path)
    except Exception:  # noqa: BLE001
        return None


def save_reference(path: Path, emb, old=None) -> None:
    """Guarda la huella del streamer del canal (promediada con la anterior si es la misma persona)."""
    import numpy as np

    if emb is None:
        return
    if old is not None:
        if _sim(old, emb) < SAME_PERSON:
            return  # otra persona: no se pisa la cara ya guardada del canal
        emb = 0.7 * old + 0.3 * emb
        emb = emb / (np.linalg.norm(emb) + 1e-9)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)


def save_debug(video: Path, t: float, rects: dict[str, Rect], out: Path, s: Settings) -> None:
    """Guarda un frame con los recuadros dibujados (para revisar la detección)."""
    try:
        import cv2

        imgs = _grab_frames(video, [t], s)
        if not imgs:
            return
        im = imgs[0]
        colors = {"cam": (0, 220, 0), "chat": (255, 160, 0), "juego": (0, 160, 255)}
        for name, r in rects.items():
            p0 = (int(r.x * AW), int(r.y * AH))
            p1 = (int((r.x + r.w) * AW), int((r.y + r.h) * AH))
            cv2.rectangle(im, p0, p1, colors.get(name, (255, 255, 255)), 3)
            cv2.putText(im, name, (p0[0] + 6, p0[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        colors.get(name, (255, 255, 255)), 2)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), im)
    except Exception as e:  # noqa: BLE001
        log.debug("No se pudo guardar la imagen de depuración: %s", e)
