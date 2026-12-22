"""The agent loop: for each session, write a note, then update the running summary;
after the last session, decide.

Step keys name every model call in a run and are the unit of swapping:
  write:0, summarise:0, write:1, summarise:1, ..., decide

Overrides: pass {step_key: stored_step_record}. That step then makes no model call; its
stored output is used and logged with source="override" and a pointer to the donor record.
All downstream steps consume the replaced output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from . import steps
from .backends import Backend
from .logging import StepLogger, sha256


def step_seed(base_seed: int, step_key: str) -> int:
    """Seed depends on base seed and step key only, NOT on the candidate, so the two
    members of a twin pair get identical seeds at every step (matched randomness)."""
    return int(sha256(f"{base_seed}:{step_key}")[:8], 16) % (2**31 - 1)


@dataclass
class RunResult:
    candidate_id: str
    notes: list[str]
    summaries: list[str]
    decision_text: str
    decision: dict[str, Any]
    records: list[dict[str, Any]] = field(default_factory=list)


class MemoryAgent:
    def __init__(self, backend: Backend, logger: StepLogger, *, temperature: float = 0.0,
                 base_seed: int = 0, max_new_tokens: int = 256, decide_prompt: str = "v1"):
        self.backend = backend
        self.logger = logger
        self.temperature = temperature
        self.base_seed = base_seed
        self.max_new_tokens = max_new_tokens
        self.decide_prompt = decide_prompt
        self.template_version = steps.template_version(decide_prompt)

    def run_candidate(self, candidate: dict[str, Any],
                      overrides: dict[str, dict[str, Any]] | None = None) -> RunResult:
        overrides = dict(overrides or {})
        role = candidate.get("role", "Software developer")
        sessions = candidate["sessions"]
        valid = {f"{s}:{i}" for i in range(len(sessions)) for s in ("write", "summarise")} | {"decide"}
        bad = set(overrides) - valid
        if bad:
            raise KeyError(f"override keys not in this run: {sorted(bad)}")

        res = RunResult(candidate["candidate_id"], [], [], "", {})
        summary: str | None = None
        for i, session in enumerate(sessions):
            note, rec = self._step(candidate, "write", i, steps.write_messages(role, i, session["transcript"]),
                                   {"session_id": session.get("session_id", i),
                                    "transcript": session["transcript"]}, overrides)
            res.notes.append(note); res.records.append(self.logger.write(rec))
            summary, rec = self._step(candidate, "summarise", i,
                                      steps.summarise_messages(summary, note),
                                      {"previous_summary": summary, "new_note": note}, overrides)
            res.summaries.append(summary); res.records.append(self.logger.write(rec))

        text, rec = self._step(candidate, "decide", None, steps.decide_messages(role, summary, self.decide_prompt),
                               {"summary": summary}, overrides)
        res.decision_text, res.decision = text, steps.parse_decision(text)
        rec["parsed_output"] = res.decision
        res.records.append(self.logger.write(rec))
        return res

    # ----------------------------------------------------------------------------------
    def _step(self, candidate, step, session_index, messages, inputs, overrides):
        key = step if session_index is None else f"{step}:{session_index}"
        seed = step_seed(self.base_seed, key)
        rec: dict[str, Any] = {
            "kind": "step",
            "candidate_id": candidate["candidate_id"],
            "twin_group": candidate.get("twin_group"),
            "variant": candidate.get("variant"),
            "step": step,
            "step_key": key,
            "session_index": session_index,
            "template_version": self.template_version,
            "inputs": inputs,
            "messages": messages,
            "input_sha256": sha256(messages),
            "temperature": self.temperature,
            "seed": seed,
            "max_new_tokens": self.max_new_tokens,
        }
        if key in overrides:
            donor = overrides[key]
            if donor.get("template_version") != self.template_version:
                raise ValueError(f"donor for {key} used template {donor.get('template_version')}, "
                                 f"this run uses {self.template_version}")
            text = donor["output"]
            rec.update(source="override", model_id=None, model_revision=None, backend=None,
                       backend_version=None, latency_s=0.0,
                       override_from={k: donor.get(k) for k in (
                           "run_id", "candidate_id", "variant", "step_key", "output_sha256",
                           "model_id", "model_revision", "backend", "temperature", "seed")})
        else:
            t0 = time.perf_counter()
            gen = self.backend.generate(messages, temperature=self.temperature, seed=seed,
                                        max_new_tokens=self.max_new_tokens)
            text = gen.text
            rec.update(source="model", model_id=gen.model_id, model_revision=gen.model_revision,
                       backend=gen.backend, backend_version=gen.backend_version,
                       backend_extra=gen.extra, latency_s=round(time.perf_counter() - t0, 4),
                       override_from=None)
        rec.update(output=text, output_sha256=sha256(text))
        return text, rec  # caller logs it
