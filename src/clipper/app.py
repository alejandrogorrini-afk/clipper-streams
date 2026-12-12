"""App local: una página en el navegador para pedir clips sin usar la terminal.

`clipper app` (o abrir el lanzador) levanta un servidor solo en este equipo (127.0.0.1) y abre
el navegador. Los trabajos se procesan de a uno, en orden; los clips quedan en la carpeta de
salida (`CLIPPER_OUTPUT_DIR`, por defecto `output/`).
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import platform
import queue
import subprocess
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from .config import Settings
from .models import JobSpec

log = logging.getLogger(__name__)


class Jobs:
    """Cola en memoria. Un solo hilo procesa, en orden de llegada."""

    def __init__(self, s: Settings):
        self.s = s
        self.lock = threading.Lock()
        self.items: dict[str, dict] = {}
        self.order: list[str] = []
        self.q: queue.Queue[JobSpec] = queue.Queue()
        threading.Thread(target=self._loop, daemon=True, name="trabajos").start()

    def add(self, spec: JobSpec) -> dict:
        item = {"id": spec.job_id, "url": spec.url, "estado": "En cola", "etapa": "", "pct": 0,
                "clips": [], "carpeta": "", "error": "", "creado": time.time()}
        with self.lock:
            self.items[spec.job_id] = item
            self.order.insert(0, spec.job_id)
        self.q.put(spec)
        return item

    def list(self) -> list[dict]:
        with self.lock:
            return [dict(self.items[i]) for i in self.order]

    def _set(self, jid: str, **kw) -> None:
        with self.lock:
            self.items[jid].update(kw)

    def _loop(self) -> None:
        from .pipeline import run_job

        while True:
            spec = self.q.get()
            jid = spec.job_id
            self._set(jid, estado="Procesando", etapa="Iniciando")

            def progress(stage: str, pct: float, jid: str = jid) -> None:
                self._set(jid, etapa=stage, pct=int(pct * 100))

            try:
                res = run_job(spec, self.s, progress)
                clips = [{**c, "url": f"/archivo/{Path(res['folder']).name}/{c['file']}"}
                         for c in res["clips"]]
                self._set(jid, estado="Listo", etapa="Listo", pct=100, clips=clips,
                          carpeta=res["folder"])
            except Exception as e:  # noqa: BLE001
                log.error("Trabajo %s falló:\n%s", jid, traceback.format_exc())
                msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
                self._set(jid, estado="Error", error=msg[:400])


def _open_folder(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    system = platform.system()
    if system == "Windows":
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
    elif system == "Darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def make_handler(s: Settings, jobs: Jobs):
    page = (Path(__file__).parent / "app.html").read_bytes()
    out_root = s.output_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # sin ruido en la consola
            log.debug("app: " + fmt, *args)

        def _json(self, data, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _local_only(self) -> bool:
            """Solo peticiones de esta misma página (evita que otra web use la app)."""
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost") or \
                    (origin and urlparse(origin).netloc != host):
                self._json({"error": "origen no permitido"}, 403)
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._local_only():
                return
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif path == "/api/trabajos":
                self._json(jobs.list())
            elif path == "/api/estado":
                from .doctor import ready, run_checks

                checks = run_checks(s)
                self._json({"listo": ready(checks), "carpeta": str(out_root),
                            "checks": [c.__dict__ for c in checks]})
            elif path.startswith("/archivo/"):
                self._file(unquote(path[len("/archivo/"):]))
            else:
                self._json({"error": "no existe"}, 404)

        def _file(self, rel: str) -> None:
            target = (out_root / rel).resolve()
            if out_root not in target.parents or not target.is_file():
                self._json({"error": "no existe"}, 404)
                return
            size = target.stat().st_size
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):  # el <video> del navegador pide por rangos
                a, _, b = rng[6:].split(",")[0].partition("-")
                try:
                    start = int(a) if a else max(0, size - int(b or 0))
                    end = min(int(b), size - 1) if a and b else end
                except ValueError:
                    start, end = 0, size - 1
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with target.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        def do_POST(self) -> None:  # noqa: N802
            if not self._local_only():
                return
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                data = {}
            if path == "/api/trabajos":
                try:
                    spec = JobSpec(
                        url=str(data.get("url", "")).strip(),
                        language=data.get("idioma") or "auto",
                        n_clips=data.get("clips") or "auto",
                        dur_min=float(data.get("dur_min") or 20),
                        dur_max=float(data.get("dur_max") or 60),
                        layout=data.get("layout") or "auto",
                        facecam=data.get("facecam") or "auto",
                        chat=data.get("chat") or "auto",
                        promo=data.get("promo") or "auto",
                        tema=data.get("tema") or "auto",
                    )
                    if not spec.url.startswith(("http://", "https://")) and spec.platform != "local":
                        raise ValueError("Pega un link (https://…) o la ruta de un video de tu computador")
                except Exception as e:  # noqa: BLE001
                    msg = getattr(e, "errors", None)
                    text = "; ".join(x.get("msg", "") for x in msg()) if callable(msg) else str(e)
                    self._json({"error": text}, 400)
                    return
                self._json(jobs.add(spec), 201)
            elif path == "/api/abrir-carpeta":
                jid = data.get("id")
                folder = Path(next((j["carpeta"] for j in jobs.list() if j["id"] == jid and j["carpeta"]),
                                   str(out_root)))
                folder = folder if folder.resolve() == out_root or out_root in folder.resolve().parents \
                    else out_root
                try:
                    _open_folder(folder)
                    self._json({"ok": True})
                except Exception as e:  # noqa: BLE001
                    self._json({"error": str(e), "carpeta": str(folder)}, 500)
            else:
                self._json({"error": "no existe"}, 404)

    return Handler


def serve(s: Settings, port: int = 8765, open_browser: bool = True) -> None:
    jobs = Jobs(s)
    for p in range(port, port + 20):  # si el puerto está ocupado, el siguiente libre
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", p), make_handler(s, jobs))
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"No encontré un puerto libre entre {port} y {port + 19}")
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"\n  Clipper está abierto en {url}\n  Deja esta ventana abierta mientras lo usas. "
          "Para cerrarlo: Ctrl+C o cierra la ventana.\n", flush=True)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
