"""Load a causal LM.

Qwen/Qwen3-30B-A3B-FP8 already stores its weights in float8 (about 31GB).
Its config.json carries the FP8 quantization config, so this loader must not
pass dtype=bfloat16 or a second quantization config. Transformers allows that
FP8 loader only on compute capability >= 8.9, which is an L40. An A40 (8.6)
or A100 (8.0) raises at load. Every other registered model loads in bf16.
GPT-OSS keeps the dtype stored in its own checkpoint.
DeepSeek-MoE-16B and DeepSeek-V2-Lite ship their own modeling file, so those
checkpoints are loaded with trust_remote_code. Each is bf16, about 32GB.
"""

import torch
from transformers import AutoModelForCausalLM

# Pre-quantized checkpoint. Do not quantize it again on load.
_PREQUANTIZED_FP8 = {
    "Qwen/Qwen3-30B-A3B-FP8",
}

# Remote modeling_deepseek.py. The tokenizer has no custom class.
_TRUST_REMOTE_CODE = {
    "deepseek-ai/deepseek-moe-16b-base",
    "deepseek-ai/DeepSeek-V2-Lite",
}


def load_causal_lm(model_id: str):
    """from_pretrained plus eval. The FP8 checkpoint supplies its own quant config."""
    kwargs = {"device_map": "auto"}
    if model_id not in _PREQUANTIZED_FP8:
        kwargs["dtype"] = torch.bfloat16
    if model_id in _TRUST_REMOTE_CODE:
        kwargs["trust_remote_code"] = True
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model
