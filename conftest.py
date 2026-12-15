"""Root conftest: let `pytest` run on a laptop without the training stack.

The trainer suite imports torch, ray and omegaconf (directly or through video_azr), which
only the `videoazr` conda env on the cluster has. Without this hook a plain `pytest` from
the repo root dies in collection with 16 ImportErrors and runs nothing else, so the
generator suite in tests/ could not be checked locally either.

Only a ModuleNotFoundError for one of these heavy packages turns into a skip. Any other
import error still fails collection, and on the cluster, where the packages exist, nothing
is skipped at all.
"""

import importlib.util

import pytest

HEAVY = ("torch", "ray", "omegaconf")
MISSING = tuple(m for m in HEAVY if importlib.util.find_spec(m) is None)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if not (MISSING and report.failed and isinstance(collector, pytest.Module)):
        return
    text = str(report.longrepr)
    hit = [m for m in MISSING if f"No module named '{m}'" in text]
    if hit:
        report.outcome = "skipped"
        report.longrepr = (str(collector.path), 0, f"Skipped: needs {', '.join(hit)} (training env only)")
