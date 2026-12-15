"""역할별 응답 상한(결정 #21 대응)을 vLLM 요청에 싣는 agent loop.

출처: uroboros src/train/engine.py CappedSingleTurnAgentLoop @ e229fa7.

verl 의 ``AgentLoopWorker.generate_sequences`` 는 sampling_params 를 rollout config 에서만
만들고(temperature/top_p/top_k), 생성 상한은 서버가 ``response_length`` 로 잡는다 -- 모든
역할이 같은 512. 그런데 행별 non_tensor 필드가 ``agent_loop.run(sampling_params, **kwargs)``
로 그대로 들어오고, vLLM async 서버는 ``sampling_params["max_tokens"]`` 를 존중한다
(vllm_async_server.py: "Determine max_tokens from sampling_params or use configured
response_length as default"). 그래서 행에 ``max_tokens`` 열을 싣고 여기서 sampling_params 에
옮긴다.

등록: video_azr/configs/agent_loop.yaml 을 ``actor_rollout_ref.rollout.agent.agent_loop_config_path``
로 넘기면 AgentLoopWorker(별도 Ray 프로세스, PYTHONPATH 에 azr/ 필요 -- env.sh 가 보장)가
``_target_`` 로 이 클래스를 만든다. 행의 ``agent_name`` 열이 "capped_single_turn" 이어야 이 루프를
탄다(generation.make_gen_dataproto 가 max_tokens 와 함께 붙인다). main_video_azr 가 상한이 하나라도
켜진 런에서만 경로를 채우므로, 상한이 꺼진 런은 기존 SingleTurnAgentLoop 그대로다.
"""
from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

AGENT_NAME = "capped_single_turn"


class CappedSingleTurnAgentLoop(SingleTurnAgentLoop):
    async def run(self, sampling_params: dict[str, Any], **kwargs):
        cap = kwargs.pop("max_tokens", None)
        if cap is not None and int(cap) > 0:
            sampling_params = {**sampling_params, "max_tokens": int(cap)}
        return await super().run(sampling_params, **kwargs)
