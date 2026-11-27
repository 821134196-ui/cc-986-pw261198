"""tierctl -- a simulator for a two-tier (fast/slow) local disk directory manager.

The package models the parts of a tiered-storage manager that are hard to see
from the outside:

* how object "temperature" accumulates, with *different rules* for small,
  densely accessed files and large sequential readers;
* what happens to a migration when the destination tier runs out of room and
  the object being moved gets hotter halfway through;
* where a reader is served from while a migration is still in flight, and
  when the old copy may finally be released.

Everything runs against an in-memory fake filesystem, so access traces replay
deterministically and the simulator can report migration bytes, read wait and
the exact source of every read.

Quick start::

    python -m tierctl demo
    python -m tierctl selftest
"""

from .config import Policy, preset, profile
from .engine import Engine, EngineError
from .metrics import Metrics
from .report import Run, compare_heat_rule, render_compare, render_run, run_trace, to_json
from .trace import Trace, TraceError, generate, load_trace, parse_trace

__all__ = [
    "Engine",
    "EngineError",
    "Metrics",
    "Policy",
    "Run",
    "Trace",
    "TraceError",
    "compare_heat_rule",
    "generate",
    "load_trace",
    "parse_trace",
    "preset",
    "profile",
    "render_compare",
    "render_run",
    "run_trace",
    "to_json",
]
__version__ = "0.1.0"
