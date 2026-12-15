"""Path shim for direct `python azr/scripts/smoke/<x>.py` runs.

Injects the SAME three roots as scripts/env.sh and pytest.ini, in the same
order: azr/ (video_azr), azr/verl (the vendored verl, deliberately AHEAD of
the conda env's editable verl install which points at a third, older
checkout), and the repo root (motionworld). The old per-file stanzas inserted
only azr/, so standalone runs died on `import motionworld` (review finding #3)
and, once fixed, could still resolve `verl` to the wrong checkout. Also
exports the roots via PYTHONPATH: sys.path edits only reach THIS process,
while Ray workers (buffer actors in the dry-run) are separate processes that
inherit the environment.
"""
import os
import sys
from pathlib import Path

_AZR = Path(__file__).resolve().parents[2]
_ROOTS = [str(_AZR), str(_AZR / "verl"), str(_AZR.parent)]
for _p in reversed(_ROOTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_env = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
os.environ["PYTHONPATH"] = os.pathsep.join(
    _ROOTS + [p for p in _env if p not in _ROOTS])
