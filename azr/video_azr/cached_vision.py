"""중복 비디오 행의 비전 전처리를 1회로 줄이는 RLHFDataset 대체 (2026-09-09).

채점 rollout은 같은 클립을 8행(검증은 5행)으로 반복하는데, verl agent loop는
행마다 ``dataset_cls.process_multi_modal_info``를 불러 같은 PNG 8장을 매번
디코드·리사이즈한다(2026-09-08 step 분해: 채점 생성 구간이 step의 ~28%).
이 클래스는 그 결과를 프레임 경로 목록을 키로 캐시한다 — 캐시된 텐서는 같은
입력에 대해 같은 결정적 함수(qwen_vl_utils)가 계산했을 값 그 자체이므로 모델
입력은 비트 단위로 불변이다(렌더 8프레임 수정 b498e23과 같은 논리의 무해성).

배선은 벤더 verl의 공식 확장점만 쓴다: ``data.custom_cls.path/name``이 이
파일·클래스를 가리키면 agent loop와 dataset 생성이 이 클래스를 쓴다
(rl_dataset.get_dataset_class). 벤더 코드는 수정하지 않는다.

캐시 규율:
  * 비주얼 항목이 전부 "경로 리스트 비디오"일 때만 캐시한다(우리 solver 행의
    형태). 이미지 항목이 섞이거나 비디오가 문자열(mp4)이면 원래 경로로 우회 —
    동작 변화 없음.
  * 키는 (image_patch_size, 각 비디오의 경로 튜플). 텍스트/프롬프트는 비전
    출력에 영향이 없으므로 키에 넣지 않는다.
  * 반환값 공유의 안전: 텐서는 공유하되(하류는 읽기만 한다 — HF processor가
    새 텐서를 만든다) metadata dict와 바깥 리스트는 호출마다 복사해 준다.
    audios는 캐시하지 않고 매번 추출한다(비전과 무관, 저렴).
  * 프로세스(AgentLoopWorker)별 LRU. 같은 키의 동시 요청은 per-key lock으로
    한 번만 계산한다. 디코드는 executor 스레드에서 돌려 이벤트 루프를 막지
    않는다(기존 process_vision_info 주석이 지적한 바로 그 문제의 복원).
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections import OrderedDict

from omegaconf import DictConfig

from verl.utils.dataset.rl_dataset import RLHFDataset

_MAXSIZE = int(os.environ.get("VIDEOAZR_VISION_CACHE_SIZE", "32"))


def _cache_key(messages: list[dict], image_patch_size) -> tuple | None:
    """비주얼 항목이 전부 경로-리스트 비디오일 때만 키를 만든다."""
    videos: list[tuple[str, ...]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image" or "image" in item:
                return None
            if item.get("type") == "video" or "video" in item:
                v = item.get("video")
                if not (isinstance(v, (list, tuple))
                        and all(isinstance(p, str) for p in v)):
                    return None
                # nframes/fps 같은 샘플링 키가 있으면 출력이 경로만으로 정해지지
                # 않으므로 우회한다 (우리 행은 type/video 두 키뿐).
                if set(item) - {"type", "video"}:
                    return None
                videos.append(tuple(v))
    if not videos:
        return None
    return (int(image_patch_size), tuple(videos))


class CachedVisionRLHFDataset(RLHFDataset):
    _cache: OrderedDict = OrderedDict()
    _cache_lock = threading.Lock()
    _key_locks: dict = {}
    hits = 0
    misses = 0

    @classmethod
    def _compute_or_get(cls, key, messages, image_patch_size, config):
        with cls._cache_lock:
            if key in cls._cache:
                cls._cache.move_to_end(key)
                cls.hits += 1
                return cls._cache[key]
            lock = cls._key_locks.setdefault(key, threading.Lock())
        with lock:
            with cls._cache_lock:
                if key in cls._cache:
                    cls.hits += 1
                    return cls._cache[key]
            images, videos, _ = RLHFDataset._process_multi_modal_info(
                messages, image_patch_size=image_patch_size, config=config)
            with cls._cache_lock:
                cls.misses += 1
                cls._cache[key] = (images, videos)
                cls._cache.move_to_end(key)
                while len(cls._cache) > _MAXSIZE:
                    old, _ = cls._cache.popitem(last=False)
                    cls._key_locks.pop(old, None)
            return images, videos

    @classmethod
    def _cached_process(cls, messages, image_patch_size, config):
        key = _cache_key(messages, image_patch_size)
        if key is None:
            return RLHFDataset._process_multi_modal_info(
                messages, image_patch_size=image_patch_size, config=config)
        images, videos = cls._compute_or_get(key, messages, image_patch_size,
                                             config)
        # 텐서는 공유, 컨테이너/metadata는 호출자 몫으로 복사
        videos_out = None
        if videos is not None:
            videos_out = []
            for pair in videos:
                if (isinstance(pair, tuple) and len(pair) == 2
                        and isinstance(pair[1], dict)):
                    videos_out.append((pair[0], dict(pair[1])))
                else:
                    videos_out.append(pair)
        audios = cls._extract_audio_info(messages)
        return images, videos_out, audios

    @classmethod
    def _process_multi_modal_info(cls, messages, image_patch_size,
                                  config: DictConfig):
        return cls._cached_process(messages, image_patch_size, config)

    @classmethod
    async def process_multi_modal_info(cls, messages, image_patch_size,
                                       config: DictConfig):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, lambda: cls._cached_process(messages, image_patch_size,
                                              config))
