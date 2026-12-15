"""Motion World Generator — deterministic synthetic video for VideoLLM motion diagnosis.

PoC scope is E1 (Open Field) x L0 (direction reading). See
doc/generator/03_mission_direction_poc.md for the governing spec (spec_version 0.3).

The load-bearing invariant: ``state(spec, t)`` is the single closed-form source of
truth for rendering, ground truth, and validation. Nothing may recover ground truth
by inspecting rendered frames.
"""

SPEC_VERSION = "0.3"

__all__ = ["SPEC_VERSION"]
