# Model specs (layers_attr, gate_attr, experts_attr, moe_layer_indices, top_k)
#
# slug is the folder under configs/, results/, logs/, and figs/.
# experts_style:
#   "modulelist" — mlp.experts is one MLP per expert. A forward hook sees f_j
#     before the router weight. Mixtral and Qwen skip experts that got no tokens.
#   "fused" — one module holds every expert (GPT-OSS). Per-expert hooks do not apply.
# gate_kind, when set to "deepseek", means the gate top-ks inside its forward and
#   returns (topk_idx, topk_weight, aux_loss). A logit hook is too late, so
#   PathController replaces that forward. Absent means the gate returns logits.
# norm_topk_prob, when set, overrides the checkpoint. Mixtral always divides the
# top-k softmax by its sum and has no such field. Qwen and OLMoE leave it unset
# so the value is read from model.config.

from typing import Any

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "allenai/OLMoE-1B-7B-0924": {
        "slug": "olmoe",
        "layers_attr": "model.layers",
        "gate_attr": "mlp.gate",
        "experts_attr": "mlp.experts",
        "experts_style": "modulelist",
        "moe_layer_indices": list(range(16)),  # 16 MoE layers
        "num_experts": 64,                      # 64 experts per layer
        "top_k": 8,                             # 8 active experts
    },
    "mistralai/Mixtral-8x7B-v0.1": {
        "slug": "mixtral_8x7b",
        "layers_attr": "model.layers",
        "gate_attr": "mlp.gate",
        "experts_attr": "mlp.experts",
        "experts_style": "modulelist",
        # Hardcoded in MixtralSparseMoeBlock. The config field is num_local_experts.
        "norm_topk_prob": True,
        "moe_layer_indices": list(range(32)),
        "num_experts": 8,
        "top_k": 2,
    },
    "Qwen/Qwen3-30B-A3B": {
        "slug": "qwen3_30b",
        "layers_attr": "model.layers",
        "gate_attr": "mlp.gate",
        "experts_attr": "mlp.experts",
        "experts_style": "modulelist",
        # All 48 layers are MoE: mlp_only_layers is empty and decoder_sparse_step is 1.
        # norm_topk_prob is true on this checkpoint and is read from model.config.
        "moe_layer_indices": list(range(48)),
        "num_experts": 128,
        "top_k": 8,
    },
    # Same architecture as the bf16 checkpoint. Weights are already float8.
    "Qwen/Qwen3-30B-A3B-FP8": {
        "slug": "qwen3_30b",
        "layers_attr": "model.layers",
        "gate_attr": "mlp.gate",
        "experts_attr": "mlp.experts",
        "experts_style": "modulelist",
        "moe_layer_indices": list(range(48)),
        "num_experts": 128,
        "top_k": 8,
    },
    "openai/gpt-oss-20b": {
        "slug": "gpt_oss_20b",
        "layers_attr": "model.layers",
        # GptOssTopKRouter. Top-k runs inside this module, so a forward hook is too late.
        "gate_attr": "mlp.router",
        "experts_attr": "mlp.experts",
        "experts_style": "fused",
        "moe_layer_indices": list(range(24)),
        "num_experts": 32,
        "top_k": 4,
    },
    # Layer 0 is dense (first_k_dense_replace=1). expert_path[0] is decoder layer 1.
    # Two shared experts always run and are not routed ids, so they are not masked.
    # norm_topk_prob is false on this checkpoint and is read from model.config.
    "deepseek-ai/deepseek-moe-16b-base": {
        "slug": "deepseek_moe_16b",
        "layers_attr": "model.layers",
        "gate_attr": "mlp.gate",
        "experts_attr": "mlp.experts",
        "experts_style": "modulelist",
        "gate_kind": "deepseek",
        "moe_layer_indices": list(range(1, 28)),
        "num_experts": 64,
        "top_k": 6,
    },
    # 27 decoder layers. Layer 0 is dense (first_k_dense_replace=1, moe_layer_freq=1).
    # expert_path[0] is decoder layer 1. Two shared experts always run and are not routed ids.
    # The gate top-ks inside its forward, in float32, then multiplies routed_scaling_factor.
    "deepseek-ai/DeepSeek-V2-Lite": {
        "slug": "deepseek_v2_lite",
        "layers_attr": "model.layers",
        "gate_attr": "mlp.gate",
        "experts_attr": "mlp.experts",
        "experts_style": "modulelist",
        "gate_kind": "deepseek",
        "moe_layer_indices": list(range(1, 27)),
        "num_experts": 64,
        "top_k": 6,
    },
}

def get_model_spec(model_id: str) -> dict[str, Any]:
    if model_id not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY.keys())
        raise KeyError(
            f"Model '{model_id}' is not in MODEL_REGISTRY. Supported models: {supported}"
        )
    return MODEL_REGISTRY[model_id]


def model_slug(model_id: str) -> str:
    """Folder name under configs/, results/, logs/, and figs/."""
    return get_model_spec(model_id)["slug"]
