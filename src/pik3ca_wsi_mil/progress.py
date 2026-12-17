"""Progress file for long jobs, shown by scripts/progress_window.py (opens automatically).

The job writes ``logs/progress_<name>.json`` about once a second. A controllable job also reads
``logs/control_<name>.json``, written by the window's Pause / Resume / Stop buttons, at safe points
(``checkpoint()``): pause waits there, stop raises :class:`StopRequested` so the job can clean up and exit.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class StopRequested(Exception):
    """The user pressed Stop in the progress window."""


class Progress:
    """Writes a small JSON file about once a second.

    items   = the big steps (slides, fold trainings, patients...), shown on the top bar
    current = progress inside the current item (patches, epochs...), shown on the second bar
    info    = one free text line (e.g. the latest AUC, the download of the next slide)
    """

    def __init__(self, name: str, title: str, total: int, item_name: str, unit: str, open_window: bool = True,
                 controllable: bool = False):
        (ROOT / "logs").mkdir(exist_ok=True)
        self.path = ROOT / "logs" / f"progress_{name}.json"
        self.control_path = ROOT / "logs" / f"control_{name}.json"
        self.last = 0.0
        self.paused_seconds = 0.0
        self.state = {"title": title, "item_name": item_name, "unit": unit, "items_total": total, "items_done": 0,
                      "current": "", "current_done": 0, "current_total": 0, "rate": None, "eta_seconds": None,
                      "info": "", "started": time.time(), "updated": time.time(), "finished": False, "error": None,
                      "controllable": controllable, "paused": False, "stopped": False}
        if controllable:
            self._write_json(self.control_path, {"command": "run"})
        self.write(force=True)
        if open_window:
            self.open_window()

    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        for _ in range(5):
            try:
                tmp.replace(path)
                return
            except OSError:  # the window was reading it
                time.sleep(0.05)

    def write(self, force: bool = False, **changes) -> None:
        self.state.update(changes, updated=time.time())
        if not force and time.time() - self.last < 1.0:
            return
        self.last = time.time()
        self._write_json(self.path, self.state)

    def command(self) -> str:
        try:
            return json.loads(self.control_path.read_text(encoding="utf-8")).get("command", "run")
        except (OSError, ValueError):
            return "run"

    def checkpoint(self) -> None:
        """Call at safe points: waits while paused, raises StopRequested on stop."""
        cmd = self.command()
        if cmd == "pause":
            start = time.time()
            self.write(force=True, paused=True)
            while (cmd := self.command()) == "pause":
                time.sleep(1.0)
                self.write(force=True, paused=True)
            self.paused_seconds += time.time() - start
            self.write(force=True, paused=False)
        if cmd == "stop":
            raise StopRequested

    def done(self) -> None:
        self.write(force=True, finished=True, eta_seconds=0)

    def stopped(self) -> None:
        self.write(force=True, stopped=True, eta_seconds=None)

    def failed(self, exc: BaseException) -> None:
        self.write(force=True, error=f"{type(exc).__name__}: {exc}"[:300])

    def open_window(self) -> None:
        pythonw = Path(sys.executable).with_name("pythonw.exe")
        exe = str(pythonw if pythonw.exists() else sys.executable)
        try:
            subprocess.Popen([exe, str(ROOT / "scripts" / "progress_window.py"), str(self.path)],
                             creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
        except OSError as exc:
            print(f"progress window could not be opened: {exc}")
