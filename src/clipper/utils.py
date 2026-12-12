"""Utilidades: logging, subprocess, caché JSON."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

log = logging.getLogger("clipper")


def setup_logging(level: int = logging.INFO, logfile: Path | None = None) -> None:
    # En Windows, si la salida se redirige a un archivo, Python usa cp1252 y los
    # emojis/acentos rompen el programa: forzamos UTF-8.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if logfile:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class CommandError(RuntimeError):
    pass


def run(cmd: Sequence[str | Path], cwd: Path | None = None, capture: bool = True,
        timeout: float | None = None) -> subprocess.CompletedProcess:
    args = [str(c) for c in cmd]
    log.debug("$ %s", " ".join(args))
    p = subprocess.run(
        args, cwd=cwd, capture_output=capture, text=True, encoding="utf-8",
        errors="replace", timeout=timeout,
    )
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "")[-2000:]
        raise CommandError(f"Fallo ({p.returncode}): {args[0]} ...\n{tail}")
    return p


def which_or_fail(binary: str) -> str:
    path = shutil.which(binary)
    if not path:
        raise CommandError(f"No se encontró '{binary}' en el PATH")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
