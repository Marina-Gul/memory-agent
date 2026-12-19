"""Minimal multi-session memory agent: write -> summarise -> decide, with per-step logs.

Every model call is logged with its exact input, output, model id/revision, temperature and
seed, and any step's output can be replaced by a stored output (for step-swap attribution).
"""

__version__ = "0.1.0"

from .agent import MemoryAgent, RunResult
from .backends import Generation, get_backend
from .logging import StepLogger, load_records, overrides_from_log

__all__ = [
    "MemoryAgent",
    "RunResult",
    "Generation",
    "get_backend",
    "StepLogger",
    "load_records",
    "overrides_from_log",
    "__version__",
]
