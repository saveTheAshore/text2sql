"""Sample fixed GRPO groups with the current LoRA and retain behavior log probabilities."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import MODEL_PATH
from posttrain.m2_e1 import write_adapter
from posttrain.protocol import DECODE
from posttrain.sft_generate import trim


class Rollouts:
    def __init__(self):
        os.environ["VLLM_USE_V1"] = "0"
        from vllm import LLM

        self.engine = LLM(model=str(MODEL_PATH), quantization="bitsandbytes", load_format="bitsandbytes",
                          dtype="bfloat16", enable_lora=True, max_lora_rank=8, max_loras=1,
                          gpu_memory_utilization=0.37, max_model_len=4096, max_num_seqs=16,
                          enforce_eager=True, disable_log_stats=True, enable_prefix_caching=False)
        self.snapshot = None
        self.request = None

    def __call__(self, model, rows, seed, batch, policy_step, temperature):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        if not rows:
            return [], None
        if self.request is None or self.request.lora_int_id != policy_step + 1:
            if self.snapshot is not None:
                self.engine.llm_engine.remove_lora(self.request.lora_int_id)
                self.snapshot.cleanup()
            self.snapshot = TemporaryDirectory(prefix="e2-live-lora-")
            path = Path(self.snapshot.name) / "adapter"
            write_adapter(model, path)
            self.adapter_sha256 = sha256_file(path / "adapter_model.safetensors")
            self.request = LoRARequest(f"e2-step-{policy_step}", policy_step + 1, str(path))
        settings = SamplingParams(
            n=4, temperature=temperature, top_p=1.0, top_k=-1, seed=seed + batch,
            max_tokens=DECODE["max_new_tokens"], stop_token_ids=DECODE["eos_token_id"],
            detokenize=False, logprobs=1,
        )
        output = self.engine.generate([{"prompt_token_ids": row["input_ids"]} for row in rows],
                                      settings, lora_request=self.request, use_tqdm=False)
        sequences = []
        for row, group in zip(rows, output, strict=True):
            if group.prompt_token_ids != row["input_ids"] or len(group.outputs) != 4:
                raise ValueError("vLLM returned an unexpected prompt or group size")
            candidates = []
            for item in sorted(group.outputs, key=lambda candidate: candidate.index):
                tokens, reason = trim(list(item.token_ids))
                if reason != item.finish_reason:
                    raise ValueError("vLLM finish reason disagrees with the frozen stop protocol")
                logprobs = [values[token].logprob for token, values in zip(tokens, item.logprobs, strict=True)]
                candidates.append((tokens, logprobs))
            sequences.append(candidates)
        return sequences, self.adapter_sha256
