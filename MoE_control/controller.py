import torch
import torch.nn.functional as F
from MoE_control.registry import get_model_spec
#from MoE_control.path_builder import build_expert_mask
# Hook manager supporting modes: "ablate", "keep", "pathway", "bias".

# force down certain experts or prune

def _get_attr(obj, attr_path: str):
    """Attribute path"""
    # generic helper function for registry names
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def apply_expert_logits(logits, row_mask, mode: str, bias_strength: float, floor: float):
    """Edit router logits. True in row_mask means the expert is named in expert_path.

    ablate floors the named experts. keep and pathway floor every other expert
    on a row that names at least one, so the router can use only that set. A row
    of all False is left alone, and an empty expert_path layer stays dynamic. bias adds
    bias_strength to the named experts. force is unimplemented. The caller picks
    the floor: -1e9 where the gate softmaxes, and the dtype minimum where the
    router top-ks the raw logits.
    """
    if mode == "ablate":
        if not row_mask.any():
            return logits
        edited = logits.clone()
        edited[row_mask] = floor
        return edited
    if mode in ("keep", "pathway"):
        # Block the complement only where this token named someone.
        named = row_mask.any(dim=-1, keepdim=True)
        block = named & ~row_mask
        if not block.any():
            return logits
        edited = logits.clone()
        edited[block] = floor
        return edited
    if mode == "bias":
        if not row_mask.any():
            return logits
        edited = logits.clone()
        edited[row_mask] = edited[row_mask] + bias_strength
        return edited
    if mode == "force":
        return logits
    raise ValueError(f"unknown mode {mode!r}")


def fit_keep_mass(
    full_w: torch.Tensor, kept_w: torch.Tensor, named_rows: torch.Tensor,
) -> torch.Tensor:
    """Scale keep weights so each named token sums to the unmasked top-k mass.

    full_w and kept_w are [tokens, k], the weights multiplied onto expert
    outputs. named_rows is [tokens] bool. S is that token's own unmasked top-k
    sum. A row that named nobody stays kept_w. This is not an average over tokens.
    """
    mass = full_w.sum(dim=-1, keepdim=True)
    denom = kept_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    scaled = kept_w * (mass / denom)
    named = named_rows.reshape(-1, 1).to(device=kept_w.device)
    return torch.where(named, scaled, kept_w)


def _gpt_oss_route(router, hidden_states, row_mask, mode: str, bias_strength: float):
    """Same math as GptOssTopKRouter, with the mask applied before top-k.

    The stock router top-ks the raw logits, softmaxes those k values, and
    scatters them into a dense score vector. A forward hook sees that pair
    after the choice is made, so ablation has to live in this replacement.
    """
    # GPT was not ran for the paper but we intend include it in the future
    flat = hidden_states.reshape(-1, router.hidden_dim)
    logits = F.linear(flat, router.weight, router.bias)
    if row_mask is not None and row_mask.any():
        if row_mask.shape != logits.shape:
            raise RuntimeError(
                f"expert mask {tuple(row_mask.shape)} does not match "
                f"router logits {tuple(logits.shape)}"
            )
        # Below every real logit. top-k then fills a blocked slot from whoever is left.
        logits = apply_expert_logits(
            logits, row_mask, mode, bias_strength, torch.finfo(logits.dtype).min,
        )
    top_value, indices = torch.topk(logits, router.top_k, dim=-1)
    top_value = torch.softmax(top_value, dim=-1)
    scores = torch.zeros_like(logits).scatter_(1, indices, top_value)
    return scores, indices


def _deepseek_route(gate, hidden_states, row_mask, mode: str, bias_strength: float):
    """Same math as MoEGate.forward in eval, with the mask applied before softmax.

    The stock gate softmaxes, top-ks with sorted=False, and returns
    (topk_idx, topk_weight, aux_loss). A forward hook sees that tuple after the
    choice is made, so ablation has to live in this replacement. aux_loss is
    None because runs are eval. The returned logits are the post-mask matrix,
    before top-k, so the path file can still softmax over all 64 experts.
    The unmasked top-k is scored on the same hidden state first. A keep or
    pathway then scales its weights to that sum. An ablate is not scaled.

    DeepSeek-MoE-16B has no topk_method. Its matmul stays in the hidden dtype.
    DeepSeek-V2 sets topk_method. V2-Lite is greedy: the matmul and the softmax
    run in float32. When the gate does not renormalize the top-k weights it
    multiplies routed_scaling_factor. A grouped or noaux_tc gate is refused.
    """
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    # Absent on the 16B gate. Present on DeepSeek-V2, including V2-Lite.
    v2 = hasattr(gate, "topk_method")
    if v2:
        if gate.topk_method != "greedy":
            raise NotImplementedError(
                f"insupportable TopK function for MoE gating: {gate.topk_method}"
            )
        logits = F.linear(flat.float(), gate.weight.float(), None)
    else:
        logits = F.linear(flat, gate.weight, None)
    if getattr(gate, "scoring_func", "softmax") != "softmax":
        raise NotImplementedError(
            f"insupportable scoring function for MoE gating: {gate.scoring_func}"
        )

    def _scores(matrix: torch.Tensor) -> torch.Tensor:
        if v2:
            return matrix.softmax(dim=-1, dtype=torch.float32)
        return matrix.softmax(dim=-1)

    # Unmasked top-k first, from the hidden state this layer just received.
    # S is that sum. The mask is applied after, so a keep can be scaled back to S.
    full_scores = _scores(logits)
    full_w, full_idx = torch.topk(full_scores, k=gate.top_k, dim=-1, sorted=False)
    edited = logits
    masked = row_mask is not None and bool(row_mask.any())
    if masked:
        if row_mask.shape != logits.shape:
            raise RuntimeError(
                f"expert mask {tuple(row_mask.shape)} does not match "
                f"router logits {tuple(logits.shape)}"
            )
        # Below every real logit, so softmax gives a blocked expert no mass.
        edited = apply_expert_logits(logits, row_mask, mode, bias_strength, -1e9)
        scores = _scores(edited)
        topk_weight, topk_idx = torch.topk(scores, k=gate.top_k, dim=-1, sorted=False)
    else:
        topk_weight, topk_idx = full_w, full_idx
    # The 16B checkpoint leaves norm_topk_prob false, so those six weights stay
    # raw softmax scores. V2 multiplies routed_scaling_factor in that same case.
    # When the flag is true, both gates renormalize and V2 skips the scale.
    # A keep on a false flag would otherwise sum to about 1. Scale it to S
    # after the V2 multiply, so S is the mass that would have hit the experts.
    renorm = gate.top_k > 1 and gate.norm_topk_prob
    if renorm:
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
    elif v2:
        scale = gate.routed_scaling_factor
        full_w = full_w * scale
        topk_weight = topk_weight * scale
    if mode in ("keep", "pathway") and not renorm and masked:
        topk_weight = fit_keep_mass(full_w, topk_weight, row_mask.any(dim=-1))
    return edited, topk_idx, topk_weight


def _olmoe_route(gate, hidden_states, row_mask, mode: str, bias_strength: float):
    """Same math as OlmoeTopKRouter, then the keep mass fit when the flag is false.

    The stock router softmaxes in float32, top-ks, and returns
    (logits, weights, indices). The block multiplies those weights. A logit
    hook is too late to change the sum. norm_topk_prob is false on this
    checkpoint, so a keep would put mass about 1 on the path. The fit scales
    that token back to its unmasked top-k sum. Ablate is not scaled.

    transformers 4.57, which this repo pins, has no router module. Its gate is
    an nn.Linear and OlmoeSparseMoeBlock softmaxes that tensor itself.
    _OlmoeLinearRouter supplies the attributes this function reads, and
    _apply_olmoe_experts multiplies the fitted weights.
    """
    flat = hidden_states.reshape(-1, gate.hidden_dim)
    logits = F.linear(flat, gate.weight)
    full_probs = torch.softmax(logits, dtype=torch.float, dim=-1)
    full_w, _ = torch.topk(full_probs, gate.top_k, dim=-1)
    edited = logits
    masked = row_mask is not None and bool(row_mask.any())
    if masked:
        if row_mask.shape != logits.shape:
            raise RuntimeError(
                f"expert mask {tuple(row_mask.shape)} does not match "
                f"router logits {tuple(logits.shape)}"
            )
        edited = apply_expert_logits(logits, row_mask, mode, bias_strength, -1e9)
    probs = torch.softmax(edited, dtype=torch.float, dim=-1)
    weights, indices = torch.topk(probs, gate.top_k, dim=-1)
    if gate.norm_topk_prob:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    elif mode in ("keep", "pathway") and masked:
        weights = fit_keep_mass(full_w, weights, row_mask.any(dim=-1))
    return edited, weights.to(logits.dtype), indices


class _OlmoeLinearRouter:
    """Attributes _olmoe_route reads off the transformers 4.57 linear gate."""

    def __init__(self, linear, mlp):
        self.linear = linear
        self.mlp = mlp

    @property
    def weight(self):
        return self.linear.weight

    @property
    def top_k(self):
        return self.mlp.top_k

    @property
    def norm_topk_prob(self):
        return self.mlp.norm_topk_prob

    @property
    def hidden_dim(self):
        return self.linear.in_features


def _apply_olmoe_experts(flat, experts, weights, indices, num_experts):
    """Expert loop from OlmoeSparseMoeBlock in transformers 4.57.

    weights are [tokens, k], the values to multiply, and indices are [tokens, k].
    Every expert is called, including one that received no tokens.
    """
    final = torch.zeros(flat.shape[0], flat.shape[-1], dtype=flat.dtype, device=flat.device)
    expert_mask = F.one_hot(indices, num_classes=num_experts).permute(2, 1, 0)
    hidden_dim = flat.shape[-1]
    for expert_idx in range(num_experts):
        idx, top_x = torch.where(expert_mask[expert_idx])
        current_state = flat[None, top_x].reshape(-1, hidden_dim)
        current_hidden_states = experts[expert_idx](current_state) * weights[top_x, idx, None]
        final.index_add_(0, top_x, current_hidden_states.to(flat.dtype))
    return final


class PathController:
    """Control MoE layer Operations"""
    # notes:
    # mode is "ablate", "keep", "pathway", or "bias" ("force" is unimplemented)
    def __init__(self, model, mode: str = "ablate", bias_strength: float = 1.0):
        self.model = model
        self.mode = mode
        self.bias_strength = bias_strength
        self.expert_mask: torch.Tensor | None = None

        # we need to keep which hook we've added since PyTorch doesn't autodelete them
        self.handles: list = []
        # Fused routers and the DeepSeek gate replace forward. detach puts it back.
        self._restores: list = []
        self.trajectory = {}  # {moe_idx: logits, or {scores, indices} for a fused router}

    def set_mask(self, expert_mask: torch.Tensor | None):
        """ Updates self.expert_mask
            4d boolean mask (batch, seq_len, num_layers, num_experts),
            None for normal full pass
        """
        self.expert_mask = expert_mask

    def attach(self, model_id: str):
        """Attach forward hooks to every MoE router gate listed in the registry"""
        # we attach specific hooks for specific layers and experts of MoE

        self.detach()
        spec = get_model_spec(model_id)
        layers = _get_attr(self.model, spec["layers_attr"])
        fused = spec.get("experts_style") == "fused"
        deepseek = spec.get("gate_kind") == "deepseek"

        # find MoE layers and iterate through
        for moe_idx, layer_idx in enumerate(spec["moe_layer_indices"]):
            gate = _get_attr(layers[layer_idx], spec["gate_attr"])
            if fused:
                # The MegaBlocks kernel replaces GptOssMLP.forward and never calls the router.
                if moe_idx == 0:
                    mlp = _get_attr(layers[layer_idx], "mlp")
                    forward_fn = getattr(mlp.forward, "__func__", mlp.forward)
                    if forward_fn.__module__ != "transformers.models.gpt_oss.modeling_gpt_oss":
                        raise RuntimeError(
                            "GPT-OSS MLP forward was replaced by a hub kernel, so the "
                            "router wrapper would never run. Use the eager implementation."
                        )
                self._wrap_fused_router(gate, moe_idx)
            elif deepseek:
                # MoEGate top-ks inside forward. A hook would see the tuple too late.
                self._wrap_deepseek_gate(gate, moe_idx)
            elif spec["slug"] == "olmoe":
                mlp = _get_attr(layers[layer_idx], "mlp")
                if isinstance(gate, torch.nn.Linear):
                    # The 4.57 block softmaxes the linear output itself.
                    # A logit edit cannot fit the top-k mass.
                    self._wrap_olmoe_linear(gate, mlp, moe_idx)
                else:
                    # A router that already returns (logits, weights, indices).
                    self._wrap_olmoe_gate(gate, moe_idx)
            else:
                handle = gate.register_forward_hook(self._make_hook(moe_idx))
                self.handles.append(handle)

    def _wrap_fused_router(self, router, moe_idx: int):
        """Replace router.forward so the mask hits logits before top-k."""
        original = router.forward

        def wrapped(hidden_states):
            row_mask = None
            if self.expert_mask is not None:
                flat = hidden_states.reshape(-1, hidden_states.shape[-1])
                row_mask = self.expert_mask[:, :, moe_idx, :].reshape(-1, self.expert_mask.shape[-1])
                row_mask = row_mask[: flat.shape[0]].to(device=flat.device)
            scores, indices = _gpt_oss_route(
                router, hidden_states, row_mask, self.mode, self.bias_strength
            )
            # indices is (tokens, top_k), highest logit first. scores is dense, 0 elsewhere.
            self.trajectory[moe_idx] = {
                "scores": scores.detach().cpu(),
                "indices": indices.detach().cpu(),
            }
            return scores, indices

        router.forward = wrapped
        self._restores.append((router, original))

    def _wrap_deepseek_gate(self, gate, moe_idx: int):
        """Replace gate.forward so the mask hits logits before softmax and top-6."""
        original = gate.forward

        def wrapped(hidden_states):
            row_mask = None
            if self.expert_mask is not None:
                flat = hidden_states.reshape(-1, hidden_states.shape[-1])
                row_mask = self.expert_mask[:, :, moe_idx, :].reshape(-1, self.expert_mask.shape[-1])
                row_mask = row_mask[: flat.shape[0]].to(device=flat.device)
            logits, topk_idx, topk_weight = _deepseek_route(
                gate, hidden_states, row_mask, self.mode, self.bias_strength
            )
            # Full logits, one row per token. path_at softmaxes this matrix.
            self.trajectory[moe_idx] = logits.detach().cpu()
            return topk_idx, topk_weight, None

        gate.forward = wrapped
        self._restores.append((gate, original))

    def _wrap_olmoe_gate(self, gate, moe_idx: int):
        """Replace gate.forward so a keep is scaled to the unmasked top-k mass.

        OlmoeSparseMoeBlock unpacks (logits, weights, indices) and multiplies
        the weights. The trajectory stores the logit matrix so path_at can softmax it.
        """
        original = gate.forward

        def wrapped(hidden_states):
            row_mask = None
            if self.expert_mask is not None:
                flat = hidden_states.reshape(-1, hidden_states.shape[-1])
                row_mask = self.expert_mask[:, :, moe_idx, :].reshape(-1, self.expert_mask.shape[-1])
                row_mask = row_mask[: flat.shape[0]].to(device=flat.device)
            logits, weights, indices = _olmoe_route(
                gate, hidden_states, row_mask, self.mode, self.bias_strength
            )
            self.trajectory[moe_idx] = logits.detach().cpu()
            return logits, weights, indices

        gate.forward = wrapped
        self._restores.append((gate, original))

    def _wrap_olmoe_linear(self, gate, mlp, moe_idx: int):
        """Fit a keep inside the transformers 4.57 OLMoE block.

        The gate is an nn.Linear. The block softmaxes it and multiplies those
        weights, so a fitted tuple from the linear would crash and a logit edit
        cannot change the sum. The linear's replacement returns
        (logits, weights, indices) for the recorder. The block's replacement
        multiplies those weights and still returns (hidden, logits).
        """
        original_gate = gate.forward
        original_mlp = mlp.forward
        router = _OlmoeLinearRouter(gate, mlp)

        def wrapped_gate(hidden_states):
            row_mask = None
            if self.expert_mask is not None:
                flat = hidden_states.reshape(-1, hidden_states.shape[-1])
                row_mask = self.expert_mask[:, :, moe_idx, :].reshape(-1, self.expert_mask.shape[-1])
                row_mask = row_mask[: flat.shape[0]].to(device=flat.device)
            logits, weights, indices = _olmoe_route(
                router, hidden_states, row_mask, self.mode, self.bias_strength
            )
            self.trajectory[moe_idx] = logits.detach().cpu()
            return logits, weights, indices

        def wrapped_block(hidden_states):
            batch, seq, hidden_dim = hidden_states.shape
            flat = hidden_states.view(-1, hidden_dim)
            logits, weights, indices = gate(flat)
            weights = weights.to(hidden_states.dtype)
            mixed = _apply_olmoe_experts(flat, mlp.experts, weights, indices, mlp.num_experts)
            return mixed.reshape(batch, seq, hidden_dim), logits

        gate.forward = wrapped_gate
        mlp.forward = wrapped_block
        self._restores.append((gate, original_gate))
        self._restores.append((mlp, original_mlp))

    def detach(self):
        """Remove all active hooks and put replaced router forwards back."""
        # will be used to switch between full and non
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module, original in self._restores:
            module.forward = original
        self._restores.clear()



    def _make_hook(self, moe_idx: int):
        """Create custom hook function for a specific MoE layer"""
        # Hooks are built-in PyTorch features to incercept the forward or backward pass
        # _make_hook for specific layer of forward pass
        # creates
        def hook(module, inputs, output):
            if self.expert_mask is None:
                self.trajectory[moe_idx] = output.detach().cpu() # move to cpu to free up gpu memory
                return output

            # Reshape from (batch, seq_len, num_experts) -> (batch * seq_len, num_experts)
            layer_mask = self.expert_mask[:, :, moe_idx, :].reshape(-1, output.shape[-1])

            if not layer_mask.any():
                self.trajectory[moe_idx] = output.detach().cpu()
                return output

            # -1e9 is below every real logit. The model's own softmax then gives
            # a blocked expert no mass, including a keep slot padded past the set.
            modified_logits = apply_expert_logits(
                output, layer_mask, self.mode, self.bias_strength, -1e9,
            )

            self.trajectory[moe_idx] = modified_logits.detach().cpu()
            return modified_logits

        return hook


def self_check() -> None:
    """Ablate hits only the named ids. Keep hits only the complement, and a short set adds no mass."""
    from MoE_control.expert_norms import _returned_topk, route_on_device

    floor = -1e9
    logits = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
    ])
    mask = torch.tensor([
        [True, False, True, False],
        [False, False, False, False],
    ])
    ablated = apply_expert_logits(logits, mask, "ablate", 1.0, floor)
    if ablated[0, 0] != floor or ablated[0, 2] != floor:
        raise SystemExit(f"ablate missed a named expert {ablated[0].tolist()}")
    if ablated[0, 1] != 2.0 or ablated[0, 3] != 4.0:
        raise SystemExit(f"ablate changed an unnamed expert {ablated[0].tolist()}")
    if not torch.equal(ablated[1], logits[1]):
        raise SystemExit(f"ablate edited an empty row {ablated[1].tolist()}")

    kept = apply_expert_logits(logits, mask, "keep", 1.0, floor)
    if kept[0, 0] != 1.0 or kept[0, 2] != 3.0:
        raise SystemExit(f"keep changed a named expert {kept[0].tolist()}")
    if kept[0, 1] != floor or kept[0, 3] != floor:
        raise SystemExit(f"keep left an outsider {kept[0].tolist()}")
    if not torch.equal(kept[1], logits[1]):
        raise SystemExit(f"keep edited an empty row {kept[1].tolist()}")
    routed = apply_expert_logits(logits, mask, "pathway", 1.0, floor)
    if not torch.equal(routed, kept):
        raise SystemExit(f"pathway {routed.tolist()} does not match keep {kept.tolist()}")
    if not torch.equal(logits[0], torch.tensor([1.0, 2.0, 3.0, 4.0])):
        raise SystemExit("logits were edited in place")

    everyone = torch.ones(1, 4, dtype=torch.bool)
    if not torch.equal(apply_expert_logits(logits[:1], everyone, "keep", 1.0, floor), logits[:1]):
        raise SystemExit("keep edited a row that already names every expert")

    biased = apply_expert_logits(logits, mask, "bias", 1.5, floor)
    if biased[0, 0] != 2.5 or biased[0, 2] != 4.5 or biased[0, 1] != 2.0:
        raise SystemExit(f"bias {biased[0].tolist()}")
    if not torch.equal(biased[1], logits[1]):
        raise SystemExit("bias edited an empty row")

    # Outsiders outrank the keep set. After the floor, top-k still pads, and those pads weigh 0.
    raw = torch.tensor([[2.0, 1.0, 3.0, 0.5, 0.4, 0.2]])
    keep_mask = torch.tensor([[True, True, False, False, False, False]])
    edited = apply_expert_logits(raw, keep_mask, "keep", 1.0, floor)
    vectors = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    named_w = torch.softmax(edited[0, :2], dim=-1)
    named = named_w[0] * vectors[0] + named_w[1] * vectors[1]
    for rescale in (False, True):
        experts, gates = route_on_device(edited, 4, rescale)
        chosen = experts[0].tolist()
        if chosen[0] != 0 or chosen[1] != 1:
            raise SystemExit(f"top slots {chosen} rescale={rescale}")
        if not torch.all(gates[0, 2:] == 0):
            raise SystemExit(f"padded gates {gates[0].tolist()} rescale={rescale}")
        mixture = (gates[0].unsqueeze(-1) * vectors[experts[0]]).sum(dim=0)
        if not torch.allclose(mixture, named):
            raise SystemExit(f"mixture {mixture.tolist()} named {named.tolist()} rescale={rescale}")

    # A keep on a gate that does not renormalize is scaled to that token's
    # unmasked top-k mass. The same set as the top-k matches those weights.
    # An ablate is left as the masked softmax. An empty row stays the normal top-k.
    weight = torch.tensor([[3.0], [1.0], [0.2], [0.0]])
    hidden = torch.ones(1, 1)
    top_set = torch.tensor([[True, True, False, False]])
    short = torch.tensor([[True, False, False, False]])
    empty = torch.zeros(1, 4, dtype=torch.bool)
    direct = fit_keep_mass(
        torch.tensor([[0.5, 0.2], [0.1, 0.1]]),
        torch.tensor([[0.7, 0.3], [0.4, 0.6]]),
        torch.tensor([True, False]),
    )
    if not torch.allclose(direct[0], torch.tensor([0.49, 0.21])):
        raise SystemExit(f"fit_keep_mass scaled row {direct[0].tolist()}")
    if not torch.allclose(direct[1], torch.tensor([0.4, 0.6])):
        raise SystemExit(f"fit_keep_mass changed an unnamed row {direct[1].tolist()}")
    pair = _returned_topk((
        torch.zeros(1, 4),
        torch.tensor([[0.2, 0.1]]),
        torch.tensor([[0, 1]]),
    ))
    if pair is None or not torch.equal(pair[1], torch.tensor([[0.2, 0.1]])):
        raise SystemExit(f"returned top-k was not kept {pair}")
    if _returned_topk(torch.zeros(1, 4)) is not None:
        raise SystemExit("a logit tensor was treated as a returned top-k")

    class _Gate:
        def __init__(self, *, norm_topk_prob=False, v2=False, scale=1.0):
            self.weight = weight
            self.top_k = 2
            self.norm_topk_prob = norm_topk_prob
            self.hidden_dim = 1
            if v2:
                self.topk_method = "greedy"
                self.routed_scaling_factor = scale
                self.scoring_func = "softmax"

    def _olmoe_pack(gate, hs, mask, mode, bias):
        edited, weights, indices = _olmoe_route(gate, hs, mask, mode, bias)
        return edited, indices, weights

    def _sorted(row):
        return torch.sort(row, dim=-1, descending=True).values

    def _stock_weights(gate):
        scores = torch.softmax(weight.reshape(-1), dim=-1)
        raw, _ = torch.topk(scores, gate.top_k)
        if gate.norm_topk_prob and gate.top_k > 1:
            raw = raw / (raw.sum() + 1e-20)
        elif hasattr(gate, "topk_method"):
            raw = raw * gate.routed_scaling_factor
        return raw.reshape(1, -1)

    def _check_fit(route, gate, label):
        _, _, base_w = route(gate, hidden, None, "keep", 1.0)
        _, _, same_w = route(gate, hidden, top_set, "keep", 1.0)
        _, _, short_w = route(gate, hidden, short, "pathway", 1.0)
        _, _, ablate_w = route(gate, hidden, short, "ablate", 1.0)
        _, _, open_w = route(gate, hidden, empty, "keep", 1.0)
        stock = _stock_weights(gate)
        if not torch.allclose(_sorted(base_w), _sorted(stock), atol=1e-5):
            raise SystemExit(f"{label} baseline {base_w.tolist()} vs stock {stock.tolist()}")
        mass = base_w.sum(dim=-1)
        if gate.norm_topk_prob:
            if not torch.allclose(short_w.sum(dim=-1), torch.ones(1), atol=1e-5):
                raise SystemExit(f"{label} renorm keep sum {short_w.sum().item()}")
        else:
            if not torch.allclose(_sorted(same_w), _sorted(base_w), atol=1e-5):
                raise SystemExit(
                    f"{label} identity {same_w.tolist()} vs unmasked {base_w.tolist()}"
                )
            if not torch.allclose(short_w.sum(dim=-1), mass, atol=1e-5):
                raise SystemExit(
                    f"{label} short keep sum {short_w.sum().item()} vs mass {mass.item()}"
                )
            if torch.allclose(ablate_w.sum(dim=-1), mass, atol=1e-3):
                raise SystemExit(f"{label} ablate was scaled to the unmasked mass")
        if not torch.allclose(_sorted(open_w), _sorted(base_w), atol=1e-5):
            raise SystemExit(f"{label} empty row {open_w.tolist()} vs {base_w.tolist()}")

    _check_fit(_deepseek_route, _Gate(), "deepseek")
    _check_fit(_deepseek_route, _Gate(norm_topk_prob=True), "deepseek-renorm")
    _check_fit(_deepseek_route, _Gate(v2=True, scale=2.0), "deepseek-v2")
    _check_fit(_olmoe_pack, _Gate(), "olmoe")
    _check_fit(_olmoe_pack, _Gate(norm_topk_prob=True), "olmoe-renorm")

    # The 4.57 block multiplies the fitted weights. A one-expert keep should
    # write about S times that expert, and the linear-gate view should match.
    linear = torch.nn.Linear(1, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(weight)

    class _Block:
        top_k = 2
        norm_topk_prob = False
        num_experts = 4

    view = _OlmoeLinearRouter(linear, _Block())
    _, view_w, view_idx = _olmoe_route(view, hidden, short, "pathway", 1.0)
    _, gate_w, gate_idx = _olmoe_route(_Gate(), hidden, short, "pathway", 1.0)
    if not torch.allclose(view_w, gate_w) or not torch.equal(view_idx, gate_idx):
        raise SystemExit(f"linear router {view_w.tolist()} {view_idx.tolist()}")

    def _expert(vec):
        def forward(x):
            return vec.expand(x.shape[0], -1)
        return forward

    vectors = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.0, 0.0]),
    ]
    mixed = _apply_olmoe_experts(
        torch.ones(1, 2), [_expert(v) for v in vectors], view_w, view_idx, 4,
    )
    slot = int((view_idx[0] == 0).nonzero()[0])
    expected = torch.zeros(2)
    expected[0] = view_w[0, slot]
    if not torch.allclose(mixed[0], expected, atol=1e-5):
        raise SystemExit(f"fitted mixture {mixed[0].tolist()} expected {expected.tolist()}")
    print("self-check passed")


if __name__ == "__main__":
    self_check()
