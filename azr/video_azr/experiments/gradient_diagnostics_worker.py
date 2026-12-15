"""Opt-in worker subclass. The vendor's update loop is inherited unchanged."""
from verl.utils import tensordict_utils as tu
from verl.workers.engine_workers import TrainingWorker

from video_azr.experiments.gradient_diagnostics import GradientDiagnostics
from video_azr.worker import AdapterActorRolloutRefWorker


class DiagnosticTrainingWorker(TrainingWorker):
    def train_batch(self, data):
        if not hasattr(self, "gradient_diagnostics"):
            self.gradient_diagnostics = GradientDiagnostics(
                self.engine,
                tu.get(data, "gradient_diagnostics_dir") + "/gradient_diagnostics.jsonl",
                self.model_config.lora_adapter_path,
                gate=tu.get(data, "gradient_diagnostics_gate", default="hard"))
        with self.gradient_diagnostics.hooks():
            return super().train_batch(data)


# 어댑터 저장 워커를 상속해 두 opt-in 이 같은 런에서 함께 켜질 수 있게 한다.
class DiagnosticActorRolloutRefWorker(AdapterActorRolloutRefWorker):
    actor_worker_cls = DiagnosticTrainingWorker
