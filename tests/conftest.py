"""Shared fixtures.

The suite runs against a **procedurally built** asset registry rather than the
imported COCO/Places assets, so it works on a fresh checkout with no import step
and stays fast. Pass ``--real-assets`` to point the asset-dependent tests at the
genuine registry instead.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Import paths come from pytest.ini's pythonpath (repo root + azr + azr/verl).

# Guard against dict-ordering leaks influencing output.
os.environ.setdefault("PYTHONHASHSEED", "0")

from motionworld import spec as S  # noqa: E402
from motionworld.assets import Registry, sha256_file  # noqa: E402


def pytest_addoption(parser):
    parser.addoption(
        "--real-assets", action="store_true",
        help="run asset tests against assets/ instead of the synthetic fixture set",
    )


@pytest.fixture(scope="session")
def registry(request, tmp_path_factory) -> Registry:
    if request.config.getoption("--real-assets"):
        from motionworld.assets import load_registry
        return load_registry()

    root = tmp_path_factory.mktemp("assets")
    (root / "fg_cutout").mkdir()
    (root / "bg_real").mkdir()
    rng = np.random.default_rng(np.random.SeedSequence(entropy=12345))

    assets = []
    for i in range(4):
        # A solid disc sticker: high alpha coverage, unambiguous mean colour.
        n = 128
        yy, xx = np.mgrid[0:n, 0:n]
        alpha = (((xx - n / 2) ** 2 + (yy - n / 2) ** 2) <= (n / 2 - 2) ** 2)
        col = [(240, 60, 60), (60, 240, 90), (250, 210, 40), (120, 90, 240)][i]
        arr = np.zeros((n, n, 4), np.uint8)
        arr[..., :3] = np.array(col, np.uint8)
        arr[..., 3] = alpha.astype(np.uint8) * 255
        rel = Path("fg_cutout") / f"fg_test_{i}.png"
        Image.fromarray(arr).save(root / rel)
        assets.append({
            "asset_id": f"fg_test_{i}", "kind": "fg_cutout", "path": str(rel),
            "sha256": sha256_file(root / rel), "mean_rgb": list(col),
            "px": [n, n], "source": {"dataset": "synthetic"}, "geometry": {},
        })

    for i in range(4):
        n = 256
        base = np.array([(20, 30, 60), (30, 70, 40), (70, 40, 40), (50, 50, 50)][i])
        arr = np.clip(base + rng.integers(-18, 19, (n, n, 3)), 0, 255).astype(np.uint8)
        rel = Path("bg_real") / f"bg_test_{i}.png"
        Image.fromarray(arr).save(root / rel)
        assets.append({
            "asset_id": f"bg_test_{i}", "kind": "bg_real", "path": str(rel),
            "sha256": sha256_file(root / rel),
            "mean_rgb": [int(v) for v in arr.reshape(-1, 3).mean(0).round()],
            "px": [n, n], "source": {"dataset": "synthetic"}, "geometry": {},
        })

    manifest = {"manifest_version": 1, "assets": assets, "aggregate_sha256": "test"}
    splits = {
        "fg_cutout": {"train": ["fg_test_0", "fg_test_1", "fg_test_2"], "eval": ["fg_test_3"]},
        "bg_real": {"train": ["bg_test_0", "bg_test_1", "bg_test_2"], "eval": ["bg_test_3"]},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "splits.json").write_text(json.dumps(splits))
    return Registry(root, manifest, splits)


def build_spec(
    *, shape="circle", size_px=22.0, velocity=(58.0, 0.0), start=(300.0, 448.0),
    bg_type="plain", texture_kind=None, bg_asset=None,
    app_type="primitive", fg_asset=None, color=(255, 220, 0),
    seed=8841, condition="uniform", is_static=False,
) -> S.Spec:
    """Construct a resolved, PoC-legal spec."""
    return S.resolve_spec(S.Spec(
        seed=seed,
        meta=S.MetaSpec(condition=condition, is_static=is_static),
        background=S.BackgroundSpec(
            type=bg_type, asset_id=bg_asset, texture_kind=texture_kind),
        objects=[S.ObjectSpec(
            appearance=S.AppearanceSpec(
                type=app_type, shape=shape, asset_id=fg_asset,
                size_px=size_px, color=list(color)),
            start_xy=list(start),
            segments=[S.Segment(0.0, 4.0, list(velocity))],
        )],
        camera=S.CameraSpec(segments=[S.Segment(0.0, 4.0, [0.0, 0.0])]),
    ))


@pytest.fixture
def spec_plain():
    return build_spec()


@pytest.fixture
def spec_texture():
    return build_spec(bg_type="texture", texture_kind="checkerboard", shape="triangle")


@pytest.fixture
def spec_photo(registry):
    return build_spec(
        bg_type="real_crop", bg_asset=registry.list("bg_real", "train")[0],
        app_type="cutout", fg_asset=registry.list("fg_cutout", "train")[0],
        size_px=26.0,
    )
