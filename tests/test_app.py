"""App local: rutas de archivos, validación de trabajos y origen de las peticiones."""
import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from clipper import transcribe
from clipper.app import make_handler
from clipper.config import Settings
from clipper.models import detect_platform


class FakeJobs:
    def __init__(self):
        self.added = []

    def add(self, spec):
        self.added.append(spec)
        return {"id": spec.job_id, "url": spec.url}

    def list(self):
        return [{"id": s.job_id, "carpeta": ""} for s in self.added]


@pytest.fixture
def server(tmp_path):
    out = tmp_path / "output"
    (out / "trabajo").mkdir(parents=True)
    (out / "trabajo" / "clip.mp4").write_bytes(b"0123456789")
    (tmp_path / "secreto.txt").write_text("no")
    jobs = FakeJobs()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Settings(output_dir=out), jobs))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], jobs, tmp_path
    httpd.shutdown()


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.request(method, path, body=json.dumps(body) if body is not None else None,
              headers={"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    return r.status, r.read(), r


def test_sirve_archivos_de_salida_con_rangos(server):
    port, _, _ = server
    st, body, _ = req(port, "GET", "/archivo/trabajo/clip.mp4")
    assert st == 200 and body == b"0123456789"
    st, body, r = req(port, "GET", "/archivo/trabajo/clip.mp4", headers={"Range": "bytes=2-4"})
    assert st == 206 and body == b"234" and r.getheader("Content-Range") == "bytes 2-4/10"
    st, _, _ = req(port, "GET", "/archivo/trabajo/clip.mp4", headers={"Range": "bytes=50-"})
    assert st == 416


@pytest.mark.parametrize("ruta", ["/archivo/../secreto.txt", "/archivo/%2e%2e/secreto.txt",
                                  "/archivo/trabajo/../../secreto.txt"])
def test_no_sale_de_la_carpeta_de_salida(server, ruta):
    port, _, _ = server
    st, body, _ = req(port, "GET", ruta)
    assert st == 404 and b"no" not in body.replace(b"no existe", b"")


def test_crea_trabajo_con_link(server):
    port, jobs, _ = server
    st, body, _ = req(port, "POST", "/api/trabajos",
                      {"url": "https://www.twitch.tv/videos/123", "clips": 3, "idioma": "es"})
    assert st == 201 and len(jobs.added) == 1
    assert jobs.added[0].n_clips == 3 and jobs.added[0].platform == "twitch"


def test_crea_trabajo_con_video_local(server):
    port, jobs, tmp = server
    video = tmp / "stream.mp4"
    video.write_bytes(b"x")
    st, _, _ = req(port, "POST", "/api/trabajos", {"url": str(video)})
    assert st == 201 and jobs.added[0].platform == "local"


@pytest.mark.parametrize("url", ["", "hola", "/no/existe.mp4"])
def test_rechaza_entradas_invalidas(server, url):
    port, jobs, _ = server
    st, _, _ = req(port, "POST", "/api/trabajos", {"url": url})
    assert st == 400 and not jobs.added


def test_rechaza_otros_sitios(server):
    port, jobs, _ = server
    st, _, _ = req(port, "POST", "/api/trabajos", {"url": "https://www.twitch.tv/videos/1"},
                   headers={"Origin": "https://malo.example"})
    assert st == 403
    st, _, _ = req(port, "GET", "/api/trabajos", headers={"Host": "malo.example:80"})
    assert st == 403
    assert not jobs.added


def test_detecta_video_local(tmp_path):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    assert detect_platform(str(f)) == "local"
    assert detect_platform(f.as_uri()) == "local"
    assert detect_platform("https://youtu.be/abc") == "youtube"


def test_elige_transcriptor(tmp_path, monkeypatch):
    s = Settings(whisper_cpp_bin=str(tmp_path / "no-existe"))
    monkeypatch.setattr(transcribe, "faster_whisper_ready", lambda: True)
    assert transcribe.backend(s) == "fasterwhisper"
    monkeypatch.setattr(transcribe, "faster_whisper_ready", lambda: False)
    with pytest.raises(RuntimeError):
        transcribe.backend(s)
    assert transcribe.backend(Settings(whisper_backend="none")) == "none"
