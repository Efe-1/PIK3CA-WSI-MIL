"""Problems that need a person (or Claude) to look: one line each in logs/alerts.log.

Long unattended jobs (dataset build supervisor, pipeline) call ``alert`` when they cannot solve a problem by
themselves. A watcher (Claude's background check, or the user) reads the file; ``status`` keeps the current
state of the supervisor in logs/supervisor_status.json.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALERTS = ROOT / "logs" / "alerts.log"
STATUS = ROOT / "logs" / "supervisor_status.json"


def alert(source: str, message: str) -> None:
    ALERTS.parent.mkdir(exist_ok=True)
    with open(ALERTS, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  [{source}] {message}\n")


def set_status(state: str, message: str = "", **extra) -> None:
    """state: running | waiting | alert | done | stopped"""
    STATUS.parent.mkdir(exist_ok=True)
    data = {"state": state, "message": message, "time": datetime.now().isoformat(timespec="seconds"),
            "unix": time.time(), **extra}
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(STATUS)
