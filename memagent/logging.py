"""Per-step JSONL logging and loading stored outputs for step swaps.

One run = one JSONL file. Line 1 is a `run_manifest` record; every later line is a
`step` record. A step record holds everything needed to reproduce or replace that step:
the exact chat messages sent, the structured inputs, the raw output, model id and
revision, backend version, temperature, seed and max_new_tokens.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1


def sha256(obj: Any) -> str:
    data = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class StepLogger:
    def __init__(self, out_dir: str | Path, run_id: str | None = None):
        self.run_id = run_id or time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self.path = Path(out_dir) / f"run_{self.run_id}.jsonl"
        self._fh = None  # opened on first write, so a run that fails to start leaves no file

    def write(self, record: dict[str, Any]) -> dict[str, Any]:
        record = {"schema_version": SCHEMA_VERSION, "run_id": self.run_id,
                  "logged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record}
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()
        return record

    def manifest(self, config: dict[str, Any]) -> dict[str, Any]:
        from . import __version__
        return self.write({"kind": "run_manifest", "memagent_version": __version__,
                           "python": platform.python_version(), "platform": platform.platform(),
                           **config})

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_records(paths: str | Path | Iterable[str | Path]) -> list[dict[str, Any]]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            out.extend(json.loads(line) for line in fh if line.strip())
    return out


def overrides_from_log(records: list[dict[str, Any]], candidate_id: str,
                       step_keys: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Pick stored step records of `candidate_id` to inject into another run.

    Returns {step_key: record}. Raises if a requested step is missing or ambiguous, so a
    swap never silently falls back to a fresh model call.
    """
    wanted = list(step_keys)
    found: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("kind") == "step" and r["candidate_id"] == candidate_id and r["step_key"] in wanted:
            if r["step_key"] in found:
                raise ValueError(f"{candidate_id}/{r['step_key']} appears more than once; "
                                 "pass a single run's log")
            found[r["step_key"]] = r
    missing = [k for k in wanted if k not in found]
    if missing:
        raise KeyError(f"no stored output for {candidate_id}: {missing}")
    return found
