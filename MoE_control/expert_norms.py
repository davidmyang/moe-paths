"""Record the L2 norm of each top-k expert output.

OLMoE multiplies the expert MLP output by the router weight outside the expert
module, so a forward hook on `mlp.experts[j]` sees f_j(x) itself:

    current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]

The hook only receives the tokens routed to that expert, in the order of
`torch.where` on the one-hot expert mask. OLMoE, Mixtral, and Qwen3-MoE build
that mask the same way (transformers 4.57). `align_expert_norms` scatters those
norms back onto the top-k slots of every token.
The slot indices come from a gate hook. When the gate returns
(logits, weights, indices), those weights are the ones the block multiplies,
including a keep scaled to the unmasked top-k mass. Otherwise the hook runs
softmax and top-k on the GPU logits, the same ops the MoE block uses.
Recomputing top-k later from the CPU copy of those logits can flip a borderline
expert and then the lengths disagree.
OLMoE still calls an expert that received no tokens; that is a length-0 norm.
Mixtral and Qwen skip those experts, so the hook never runs and the slot stays
None. A missing call is an empty route only when no token selected that expert.
DeepSeek-MoE also keeps one MLP per routed expert, but MoEGate returns
(topk_idx, topk_weight, aux_loss) after top-k, and moe_infer calls each expert
in argsort order of the flattened ids. Those norms are scattered with that
order, then each token's slots are sorted by gate weight so column 0 is top-1.
The two shared experts are a separate MLP. The norm path does not hook them.
store_vectors does, and keeps that output beside the routed vectors.
Neither hook changes the values the model uses. Fused experts (GPT-OSS) are
refused: there is no per-expert module to hook.

store_vectors also keeps f_j, the expert MLP output before the router weight,
in the same top-k slots as the norms. DeepSeek additionally keeps the shared
MLP output. The L2 buffer is unchanged either way.
"""

import torch
import torch.nn.functional as F

from MoE_control.registry import get_model_spec


def _get_attr(obj, attr_path: str):
    """Walk a dotted attribute path from the registry (e.g. "mlp.experts")."""
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def config_num_experts(config) -> int:
    """Routed-expert count.

    Mixtral and GPT-OSS name it num_local_experts. DeepSeek-MoE names it
    n_routed_experts. The shared experts on that checkpoint are not in this count.
    """
    value = getattr(config, "num_experts", None)
    if value is None:
        value = getattr(config, "n_routed_experts", None)
    if value is None:
        return config.num_local_experts
    return value


def _token_logits(output) -> torch.Tensor:
    """Gate output as [seq, num_experts], still on the device that computed it."""
    logits = output["logits"] if isinstance(output, dict) else output
    logits = logits[0] if isinstance(logits, tuple) else logits
    if logits.ndim == 3:
        if logits.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got router logits {tuple(logits.shape)}")
        logits = logits[0]
    if logits.ndim != 2:
        raise ValueError(f"expected router logits [seq, num_experts], got {tuple(logits.shape)}")
    return logits


def _returned_topk(output):
    """(indices, weights) when the gate already returned its top-k.

    OlmoeTopKRouter returns (logits [seq, experts], weights [seq, k], indices
    [seq, k]). A bare logit tensor is None, and so is a tuple whose second item
    is not that shorter weight matrix. DeepSeek's (indices, weights, aux) tuple
    is read by _deepseek_topk instead.
    """
    if not (isinstance(output, tuple) and len(output) >= 3):
        return None
    logits, weights, indices = output[0], output[1], output[2]
    if not all(torch.is_tensor(item) for item in (logits, weights, indices)):
        return None
    if logits.ndim != 2 or weights.ndim != 2 or indices.ndim != 2:
        return None
    if weights.shape != indices.shape or weights.shape[-1] >= logits.shape[-1]:
        return None
    return indices, weights


def route_on_device(logits: torch.Tensor, k: int, norm_topk_prob: bool):
    """Top-k the way OlmoeSparseMoeBlock does it, on the gate's own device.

    softmax is float32 over experts, then top-k. When norm_topk_prob is set the
    k weights are rescaled to sum to 1. That rescaling is g_j in the REAP score.
    It does not change which experts were selected.
    """
    probs = torch.softmax(logits, dim=-1, dtype=torch.float)
    gates, experts = torch.topk(probs, k, dim=-1)
    if norm_topk_prob:
        gates = gates / gates.sum(dim=-1, keepdim=True)
    return experts, gates


def align_expert_norms(
    experts: torch.Tensor,
    gates: torch.Tensor,
    per_expert_norms: list[torch.Tensor],
    num_experts: int,
) -> dict[str, torch.Tensor]:
    """Scatter per-expert L2 norms back to each token's top-k slots.

    experts and gates are the GPU routing decision, shape [seq, k].
    per_expert_norms[j] follows OlmoeSparseMoeBlock's call order for expert j.
    Returns experts (long), gates (float), and norms (float), each [seq, k].
    """
    if len(per_expert_norms) != num_experts:
        raise ValueError(f"expected {num_experts} expert norm lists, got {len(per_expert_norms)}")
    experts = experts.cpu().long()
    gates = gates.detach().float().cpu()
    seq, k = experts.shape

    # Same mask the OLMoE block builds: [num_experts, k, seq].
    # torch.where walks slot (slow) then token (fast), and the expert module
    # returns its rows in that order.
    expert_mask = F.one_hot(experts, num_classes=num_experts).permute(2, 1, 0)
    norms = torch.zeros(seq, k, dtype=torch.float32)
    for expert_idx in range(num_experts):
        recorded = per_expert_norms[expert_idx]
        slot, top_x = torch.where(expert_mask[expert_idx])
        # Mixtral and Qwen do not call an expert that received nobody.
        # OLMoE does, and then recorded is a length-0 tensor, so this branch is skipped.
        if recorded is None:
            if top_x.numel() != 0:
                raise RuntimeError(
                    f"expert {expert_idx} was routed {top_x.numel()} tokens "
                    "but its forward hook did not run"
                )
            continue
        if recorded.numel() != top_x.numel():
            raise RuntimeError(
                f"expert {expert_idx} norm length {recorded.numel()} "
                f"does not match {top_x.numel()} routed tokens"
            )
        if top_x.numel():
            norms[top_x, slot] = recorded.float()

    return {"experts": experts, "gates": gates, "norms": norms}


def _vector_width(rows: list[torch.Tensor | None]) -> int:
    """Hidden size of the first stored expert output. Empty routes still carry it."""
    for recorded in rows:
        if recorded is not None and recorded.ndim == 2:
            return int(recorded.shape[-1])
    raise RuntimeError("store_vectors is set but no expert returned an output vector")


def align_expert_vectors(
    experts: torch.Tensor,
    per_expert_vectors: list[torch.Tensor | None],
    num_experts: int,
) -> torch.Tensor:
    """Scatter f_j into the same top-k slots as align_expert_norms.

    per_expert_vectors[j] is [n_tokens, hidden] in OlmoeSparseMoeBlock call order,
    or None when that expert was not called. Returns float [seq, k, hidden].
    """
    if len(per_expert_vectors) != num_experts:
        raise ValueError(f"expected {num_experts} expert vector lists, got {len(per_expert_vectors)}")
    experts = experts.cpu().long()
    seq, k = experts.shape
    hidden = _vector_width(per_expert_vectors)
    expert_mask = F.one_hot(experts, num_classes=num_experts).permute(2, 1, 0)
    vectors = torch.zeros(seq, k, hidden, dtype=torch.float32)
    for expert_idx in range(num_experts):
        recorded = per_expert_vectors[expert_idx]
        slot, top_x = torch.where(expert_mask[expert_idx])
        if recorded is None:
            if top_x.numel() != 0:
                raise RuntimeError(
                    f"expert {expert_idx} was routed {top_x.numel()} tokens "
                    "but its forward hook did not keep an output vector"
                )
            continue
        if recorded.ndim != 2 or recorded.shape[0] != top_x.numel():
            raise RuntimeError(
                f"expert {expert_idx} vector rows {getattr(recorded, 'shape', None)} "
                f"do not match {top_x.numel()} routed tokens"
            )
        if top_x.numel():
            vectors[top_x, slot] = recorded.float()
    return vectors


def moe_infer_positions(
    experts: torch.Tensor, num_experts: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per expert, (token, slot) in the order DeepseekMoE.moe_infer calls that expert.

    experts is [seq, k], the unsorted top-k the gate returned. moe_infer flattens
    token-major and argsorts on that same device. Token is flat_pos // k and slot
    is flat_pos % k. An expert that received no tokens gets two empty tensors.
    """
    _seq, k = experts.shape
    flat = experts.reshape(-1)
    # Same call as moe_infer: flat_expert_indices.argsort(), on this tensor's device.
    order = flat.argsort()
    counts = torch.bincount(flat, minlength=num_experts)
    token = torch.div(order, k, rounding_mode="floor")
    slot = order.remainder(k)
    positions = []
    start = 0
    for expert_idx in range(num_experts):
        n = int(counts[expert_idx].item())
        end = start + n
        positions.append((token[start:end].detach().cpu(), slot[start:end].detach().cpu()))
        start = end
    return positions


def align_deepseek_norms(
    experts: torch.Tensor,
    gates: torch.Tensor,
    per_expert_norms: list[torch.Tensor | None],
    num_experts: int,
    positions: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Scatter L2 norms in moe_infer call order, then rank each token's slots by weight.

    experts and gates are [seq, k] in the gate's unsorted top-k order.
    positions[j] is (token, slot) for the rows expert j just returned.
    The returned slots are sorted by gate weight descending, so column 0 is top-1.
    The model itself still receives the unsorted indices.
    """
    if len(per_expert_norms) != num_experts:
        raise ValueError(f"expected {num_experts} expert norm lists, got {len(per_expert_norms)}")
    if len(positions) != num_experts:
        raise ValueError(f"expected {num_experts} call-order lists, got {len(positions)}")
    experts = experts.detach().cpu().long()
    gates = gates.detach().float().cpu()
    seq, k = experts.shape
    norms = torch.zeros(seq, k, dtype=torch.float32)
    for expert_idx in range(num_experts):
        recorded = per_expert_norms[expert_idx]
        token, slot = positions[expert_idx]
        # moe_infer skips an expert that received nobody, so the hook never runs.
        if recorded is None:
            if token.numel() != 0:
                raise RuntimeError(
                    f"expert {expert_idx} was routed {token.numel()} tokens "
                    "but its forward hook did not run"
                )
            continue
        if recorded.numel() != token.numel():
            raise RuntimeError(
                f"expert {expert_idx} norm length {recorded.numel()} "
                f"does not match {token.numel()} routed tokens"
            )
        if token.numel():
            norms[token, slot] = recorded.float()
    rank = torch.argsort(gates, dim=-1, descending=True)
    return {
        "experts": experts.gather(1, rank),
        "gates": gates.gather(1, rank),
        "norms": norms.gather(1, rank),
    }


def align_deepseek_vectors(
    experts: torch.Tensor,
    gates: torch.Tensor,
    per_expert_vectors: list[torch.Tensor | None],
    num_experts: int,
    positions: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Scatter f_j in moe_infer call order, then rank slots by gate weight.

    The returned column 0 is top-1, matching align_deepseek_norms. The rank
    uses the unsorted gates, the same argsort that function applies.
    """
    if len(per_expert_vectors) != num_experts:
        raise ValueError(f"expected {num_experts} expert vector lists, got {len(per_expert_vectors)}")
    if len(positions) != num_experts:
        raise ValueError(f"expected {num_experts} call-order lists, got {len(positions)}")
    experts = experts.detach().cpu().long()
    gates = gates.detach().float().cpu()
    seq, k = experts.shape
    hidden = _vector_width(per_expert_vectors)
    vectors = torch.zeros(seq, k, hidden, dtype=torch.float32)
    for expert_idx in range(num_experts):
        recorded = per_expert_vectors[expert_idx]
        token, slot = positions[expert_idx]
        if recorded is None:
            if token.numel() != 0:
                raise RuntimeError(
                    f"expert {expert_idx} was routed {token.numel()} tokens "
                    "but its forward hook did not keep an output vector"
                )
            continue
        if recorded.ndim != 2 or recorded.shape[0] != token.numel():
            raise RuntimeError(
                f"expert {expert_idx} vector rows {tuple(recorded.shape)} "
                f"do not match {token.numel()} routed tokens"
            )
        if token.numel():
            vectors[token, slot] = recorded.float()
    rank = torch.argsort(gates, dim=-1, descending=True)
    return vectors.gather(1, rank.unsqueeze(-1).expand(-1, -1, hidden))


def _token_rows(hidden: torch.Tensor) -> torch.Tensor:
    """Expert or shared MLP output as float [seq, hidden] for batch size 1."""
    if hidden.ndim == 3:
        if hidden.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got output {tuple(hidden.shape)}")
        hidden = hidden[0]
    elif hidden.ndim == 1:
        hidden = hidden.unsqueeze(0)
    if hidden.ndim != 2:
        raise ValueError(f"expected output [seq, hidden], got {tuple(hidden.shape)}")
    return hidden


def _deepseek_topk(output) -> tuple[torch.Tensor, torch.Tensor]:
    """(topk_idx, topk_weight) from MoEGate, as [seq, k] for batch size 1."""
    if not isinstance(output, tuple) or len(output) < 2:
        raise ValueError(
            "expected DeepSeek gate to return (topk_idx, topk_weight, aux_loss), "
            f"got {type(output).__name__}"
        )
    indices, weights = output[0], output[1]
    if indices.ndim == 3:
        if indices.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got gate indices {tuple(indices.shape)}")
        indices = indices[0]
        weights = weights[0]
    if indices.ndim != 2 or weights.shape != indices.shape:
        raise ValueError(
            "expected topk_idx and topk_weight [seq, k], "
            f"got {tuple(indices.shape)} and {tuple(weights.shape)}"
        )
    return indices, weights


class ExpertNormRecorder:
    """Forward hooks that keep ||f_j(x)||_2 for every expert the router runs.

    store_vectors also keeps f_j itself, and on DeepSeek the shared MLP output.
    The norm hook still runs the same way when that flag is off.
    """

    def __init__(self, model, model_id: str, store_vectors: bool = False):
        self.model = model
        self.store_vectors = store_vectors
        spec = get_model_spec(model_id)
        self.spec = spec
        # The scatter has to use the k the block actually routes with.
        if model.config.num_experts_per_tok != spec["top_k"]:
            raise ValueError(
                f"config num_experts_per_tok={model.config.num_experts_per_tok} "
                f"does not match registry top_k={spec['top_k']}"
            )
        seen = config_num_experts(model.config)
        if seen != spec["num_experts"]:
            raise ValueError(
                f"config num_experts={seen} "
                f"does not match registry num_experts={spec['num_experts']}"
            )
        # Mixtral hardcodes the rescaling and has no config field, so the spec wins.
        # OLMoE and Qwen leave it unset and the checkpoint is the source of truth.
        if "norm_topk_prob" in spec:
            self.norm_topk_prob = bool(spec["norm_topk_prob"])
        else:
            self.norm_topk_prob = bool(getattr(model.config, "norm_topk_prob", False))
        self.handles: list = []
        self._buf: list[list[torch.Tensor | None]] = []
        # f_j per expert, only when store_vectors is set. Same call order as _buf.
        self._vec: list[list[torch.Tensor | None]] = []
        # DeepSeek shared MLP output [seq, hidden], one entry per MoE layer.
        self._shared: list[torch.Tensor | None] = []
        # GPU top-k for this forward: {"experts": [seq, k], "gates": [seq, k]} per layer.
        self._routing: list[dict[str, torch.Tensor] | None] = []

    def attach(self) -> None:
        """Hook every expert MLP listed in the registry. Replaces any previous hooks."""
        self.detach()
        style = self.spec.get("experts_style", "modulelist")
        if style != "modulelist":
            raise ValueError(
                f"experts_style={style!r} stores experts in one fused module; "
                "per-expert forward hooks have nothing to attach to"
            )
        layers = _get_attr(self.model, self.spec["layers_attr"])
        n_layers = len(self.spec["moe_layer_indices"])
        n_experts = self.spec["num_experts"]
        self._buf = [[None] * n_experts for _ in range(n_layers)]
        self._vec = [[None] * n_experts for _ in range(n_layers)] if self.store_vectors else []
        self._shared = [None] * n_layers if self.store_vectors else []
        self._routing = [None] * n_layers

        deepseek = self.spec.get("gate_kind") == "deepseek"
        for moe_idx, layer_idx in enumerate(self.spec["moe_layer_indices"]):
            # Read the top-k the MoE block is about to use. The hook returns the
            # gate output unchanged. DeepSeek's gate already top-k'd inside forward.
            gate = _get_attr(layers[layer_idx], self.spec["gate_attr"])
            gate_hook = self._make_deepseek_gate_hook if deepseek else self._make_gate_hook
            self.handles.append(gate.register_forward_hook(gate_hook(moe_idx)))
            experts = _get_attr(layers[layer_idx], self.spec["experts_attr"])
            if len(experts) != n_experts:
                raise ValueError(
                    f"layer {layer_idx} has {len(experts)} experts, registry says {n_experts}"
                )
            for expert_idx, expert in enumerate(experts):
                handle = expert.register_forward_hook(self._make_hook(moe_idx, expert_idx))
                self.handles.append(handle)
            if self.store_vectors and deepseek:
                # Sibling of mlp.experts. One MLP stands in for both shared experts.
                shared_attr = self.spec["experts_attr"].rsplit(".", 1)[0] + ".shared_experts"
                try:
                    shared = _get_attr(layers[layer_idx], shared_attr)
                except AttributeError as exc:
                    raise AttributeError(
                        f"layer {layer_idx} has no {shared_attr}, so the shared "
                        "MLP output cannot be saved"
                    ) from exc
                self.handles.append(shared.register_forward_hook(self._make_shared_hook(moe_idx)))

    def detach(self) -> None:
        """Remove expert hooks so later passes do not keep recording."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._buf = []
        self._vec = []
        self._shared = []
        self._routing = []

    def snapshot(self) -> list[dict[str, torch.Tensor]]:
        """Align this forward's norms to the GPU top-k, then clear the buffers.

        One dict per MoE layer, in layer order: experts, gates, norms, each [seq, k].
        With store_vectors, vectors is f_j in those same slots, [seq, k, hidden],
        and on DeepSeek shared is the shared MLP output [seq, hidden].
        Call this after the forward and before the next prompt, or the buffers mix runs.
        """
        num_experts = self.spec["num_experts"]
        n_layers = len(self.spec["moe_layer_indices"])
        if len(self._buf) != n_layers:
            raise RuntimeError("snapshot called before attach")

        deepseek = self.spec.get("gate_kind") == "deepseek"
        layers = []
        try:
            for moe_idx in range(n_layers):
                routing = self._routing[moe_idx]
                if routing is None:
                    raise RuntimeError(f"gate for MoE layer {moe_idx} was not called")
                if deepseek:
                    aligned = align_deepseek_norms(
                        routing["experts"],
                        routing["gates"],
                        self._buf[moe_idx],
                        num_experts,
                        routing["positions"],
                    )
                else:
                    aligned = align_expert_norms(
                        routing["experts"],
                        routing["gates"],
                        self._buf[moe_idx],
                        num_experts,
                    )
                if self.store_vectors:
                    if deepseek:
                        aligned["vectors"] = align_deepseek_vectors(
                            routing["experts"],
                            routing["gates"],
                            self._vec[moe_idx],
                            num_experts,
                            routing["positions"],
                        )
                        shared = self._shared[moe_idx]
                        if shared is None:
                            raise RuntimeError(
                                f"shared MLP for MoE layer {moe_idx} was not called"
                            )
                        if shared.shape[0] != aligned["experts"].shape[0]:
                            raise RuntimeError(
                                f"shared MLP length {shared.shape[0]} does not match "
                                f"sequence {aligned['experts'].shape[0]}"
                            )
                        aligned["shared"] = shared
                    else:
                        aligned["vectors"] = align_expert_vectors(
                            routing["experts"],
                            self._vec[moe_idx],
                            num_experts,
                        )
                layers.append(aligned)
        finally:
            # Drop this forward either way, so a failed align cannot leak into the next prompt.
            for row in self._buf:
                for i in range(len(row)):
                    row[i] = None
            for row in self._vec:
                for i in range(len(row)):
                    row[i] = None
            for i in range(len(self._shared)):
                self._shared[i] = None
            for i in range(len(self._routing)):
                self._routing[i] = None
        return layers

    def _make_gate_hook(self, moe_idx: int):
        """Save the top-k OLMoE is about to use. Does not modify the gate output."""
        def hook(module, inputs, output):
            # A fitted OLMoE gate returns the weights the block multiplies.
            # Re-running top-k on the logits would record the unfitted gates.
            routed = _returned_topk(output)
            if routed is None:
                experts, gates = route_on_device(
                    _token_logits(output), self.spec["top_k"], self.norm_topk_prob
                )
            else:
                experts, gates = routed
                experts = experts.long()
                gates = gates.float()
            self._routing[moe_idx] = {
                "experts": experts.detach().cpu(),
                "gates": gates.detach().cpu(),
            }

        return hook

    def _make_deepseek_gate_hook(self, moe_idx: int):
        """Save the top-6 MoEGate already chose. Does not modify the gate output.

        The argsort that recovers moe_infer's call order runs here, on the same
        device as topk_idx, before the indices are copied to CPU.
        """
        def hook(module, inputs, output):
            indices, weights = _deepseek_topk(output)
            self._routing[moe_idx] = {
                "experts": indices.detach().cpu(),
                "gates": weights.detach().float().cpu(),
                "positions": moe_infer_positions(indices, self.spec["num_experts"]),
            }

        return hook

    def _make_hook(self, moe_idx: int, expert_idx: int):
        """Store ||output||_2 for the tokens this expert just ran. Does not modify the output."""
        def hook(module, inputs, output):
            # A tuple output would be (hidden, ...); OLMoE experts return a tensor.
            hidden = output[0] if isinstance(output, tuple) else output
            # OLMoE calls the expert even when nobody was routed here. Length 0 is real.
            # Mixtral and Qwen skip that call, so this hook does not run and the slot stays None.
            flat = hidden.detach().float()
            norms = torch.linalg.vector_norm(flat, ord=2, dim=-1).reshape(-1).cpu()
            self._buf[moe_idx][expert_idx] = norms
            if self.store_vectors:
                # Same rows as the norm, kept as [n_tokens, hidden] before the gate weight.
                rows = _token_rows(flat)
                if rows.shape[0] != norms.shape[0]:
                    raise RuntimeError(
                        f"expert {expert_idx} has {rows.shape[0]} output rows "
                        f"and {norms.shape[0]} norms"
                    )
                self._vec[moe_idx][expert_idx] = rows.cpu()

        return hook

    def _make_shared_hook(self, moe_idx: int):
        """Store DeepSeek's shared MLP output. Does not modify it."""
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self._shared[moe_idx] = _token_rows(hidden.detach().float()).cpu()

        return hook
