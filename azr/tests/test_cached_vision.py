"""CachedVisionRLHFDataset — 결과 동일성·캐시 규율·안전성 (2026-09-09).

핵심 계약: 캐시가 있어도 반환값은 base RLHFDataset과 수치적으로 동일해야 한다
(그래야 모델 입력 불변이 성립하고, 진행 중/과거 run과의 비교가 유지된다).
"""
from __future__ import annotations

import asyncio
import threading

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from verl.utils.dataset.rl_dataset import RLHFDataset, get_dataset_class

import video_azr.cached_vision as cv
from video_azr.cached_vision import CachedVisionRLHFDataset, _cache_key

CFG = OmegaConf.create({})


@pytest.fixture(autouse=True)
def fresh_cache():
    CachedVisionRLHFDataset._cache.clear()
    CachedVisionRLHFDataset._key_locks.clear()
    CachedVisionRLHFDataset.hits = 0
    CachedVisionRLHFDataset.misses = 0
    yield


@pytest.fixture
def frames(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(8):
        p = tmp_path / f"f{i:02d}.png"
        Image.fromarray(rng.integers(0, 255, (56, 56, 3), dtype=np.uint8)).save(p)
        paths.append(f"file://{p}")
    return paths


def video_messages(paths, text="Which way?"):
    return [{"role": "user", "content": [
        {"type": "video", "video": list(paths)},
        {"type": "text", "text": text}]}]


def test_identical_to_base(frames):
    msgs = video_messages(frames)
    bi, bv, ba = RLHFDataset._process_multi_modal_info(
        msgs, image_patch_size=14, config=CFG)
    ci, cv_, ca = CachedVisionRLHFDataset._process_multi_modal_info(
        msgs, image_patch_size=14, config=CFG)
    assert bi == ci and ba == ca
    assert len(bv) == len(cv_) == 1
    (bt, bm), (ct, cm) = bv[0], cv_[0]
    assert torch.equal(bt, ct) and bm == cm


def test_cache_hits_and_tensor_sharing(frames):
    msgs = video_messages(frames)
    _, v1, _ = CachedVisionRLHFDataset._process_multi_modal_info(
        msgs, image_patch_size=14, config=CFG)
    # 프롬프트 텍스트가 달라도 비전 출력은 같으므로 캐시가 맞아야 한다
    _, v2, _ = CachedVisionRLHFDataset._process_multi_modal_info(
        video_messages(frames, text="different prompt"),
        image_patch_size=14, config=CFG)
    assert CachedVisionRLHFDataset.misses == 1
    assert CachedVisionRLHFDataset.hits == 1
    assert v1[0][0] is v2[0][0]          # 텐서 공유
    assert v1[0][1] is not v2[0][1]      # metadata는 복사본
    v1[0][1]["fps"] = -1                 # 호출자가 오염시켜도
    _, v3, _ = CachedVisionRLHFDataset._process_multi_modal_info(
        msgs, image_patch_size=14, config=CFG)
    assert v3[0][1].get("fps") != -1     # 캐시는 무사


def test_patch_size_and_paths_in_key(frames):
    assert _cache_key(video_messages(frames), 14) != \
        _cache_key(video_messages(frames), 16)
    assert _cache_key(video_messages(frames), 14) != \
        _cache_key(video_messages(list(reversed(frames))), 14)


def test_bypass_images_and_nonlist_video(frames, tmp_path):
    img_msgs = [{"role": "user", "content": [
        {"type": "image", "image": frames[0]},
        {"type": "text", "text": "hi"}]}]
    assert _cache_key(img_msgs, 14) is None
    mp4_msgs = [{"role": "user", "content": [
        {"type": "video", "video": "file:///x.mp4"}]}]
    assert _cache_key(mp4_msgs, 14) is None
    sampled = [{"role": "user", "content": [
        {"type": "video", "video": list(frames), "nframes": 4}]}]
    assert _cache_key(sampled, 14) is None
    text_only = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert _cache_key(text_only, 14) is None
    # 우회 경로도 base와 동일 반환
    bi, bv, ba = RLHFDataset._process_multi_modal_info(
        img_msgs, image_patch_size=14, config=CFG)
    ci, cvv, ca = CachedVisionRLHFDataset._process_multi_modal_info(
        img_msgs, image_patch_size=14, config=CFG)
    assert len(bi) == len(ci) == 1 and bv == cvv is None and ba == ca
    assert CachedVisionRLHFDataset.misses == 0  # 캐시에 안 들어감


def test_lru_bound(frames, tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "_MAXSIZE", 2)
    rng = np.random.default_rng(1)
    keys = []
    for j in range(3):
        p = tmp_path / f"alt{j}.png"
        Image.fromarray(rng.integers(0, 255, (56, 56, 3), dtype=np.uint8)).save(p)
        paths = [f"file://{p}"] * 2
        CachedVisionRLHFDataset._process_multi_modal_info(
            video_messages(paths), image_patch_size=14, config=CFG)
        keys.append(_cache_key(video_messages(paths), 14))
    assert len(CachedVisionRLHFDataset._cache) == 2
    assert keys[0] not in CachedVisionRLHFDataset._cache  # 가장 오래된 것 축출


def test_concurrent_same_key_computes_once(frames):
    msgs = video_messages(frames)
    threads = [threading.Thread(target=lambda: (
        CachedVisionRLHFDataset._process_multi_modal_info(
            msgs, image_patch_size=14, config=CFG))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert CachedVisionRLHFDataset.misses == 1
    assert CachedVisionRLHFDataset.hits == 7


def test_async_wrapper_matches_sync(frames):
    msgs = video_messages(frames)
    sync = CachedVisionRLHFDataset._process_multi_modal_info(
        msgs, image_patch_size=14, config=CFG)
    out = asyncio.run(CachedVisionRLHFDataset.process_multi_modal_info(
        msgs, image_patch_size=14, config=CFG))
    assert torch.equal(sync[1][0][0], out[1][0][0])
    assert sync[1][0][1] == out[1][0][1]


def test_custom_cls_loading_path():
    cfg = OmegaConf.create({"custom_cls": {
        "path": cv.__file__, "name": "CachedVisionRLHFDataset"}})
    cls = get_dataset_class(cfg)
    assert cls.__name__ == "CachedVisionRLHFDataset"
    assert issubclass(cls, RLHFDataset)
