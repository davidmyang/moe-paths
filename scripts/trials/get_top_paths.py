# AI GENERATED CODE
"""Record the GPU top-k expert path at the target token.

Who ran is the top-k saved on GPU by the gate hook in MoE_control.expert_norms.
k comes from the model registry. That list is the only expert list. This script
does not run a second top-k on the CPU copy of the logits: GPU and CPU softmax
can name a different last expert on a near tie, and that expert has no measured
output. A fused router (GPT-OSS) records the indices the router already chose
and skips the norm hook.

The recorder is attached after PathController. Forward hooks run in registration
order, so the recorder sees the logits the MoE block routes on. With no mask
those are the router's own logits. With an ablation mask they already have the
blocked experts set to -1e9.

Writes three files named from the config's "name", plus _<run-id> when --run-id is set.
The config lives at configs/<model>/<category>/<file>.json
(configs/olmoe/colon/foo.json -> results/olmoe/colon/):
  - results/<model>/<category>/paths/paths_<name>.json: for the target token, the GPU top-k
    ("experts"), the L2 of each expert output ("norms", same order), their
    unnormalized softmax mass ("weights", all_probs looked up by expert id), and
    the full softmax ("all_probs", indexed by expert id). experts[0] is the top-1 expert.
    k comes from the model registry.
  - results/<model>/<category>/saliency/saliency_<name>.json: S_j per expert, for every token
    and for the target token. Fused-expert models (GPT-OSS) skip this file.
  - results/<model>/<category>/norms/norms_<name>.jsonl: one prompt per line, with the GPU top-k,
    renormalized gates, and L2 norms at every token, so S_j can be recomputed for any token string.
    Fused-expert models skip this file.

When the config has expert_path, a second forward applies that mask to the final
token only (last_token_expert_mask, the same intervention as run_experiment) and
writes results/<model>/<category>/paths/paths_<name>_ablate.json with the same keys.
Saliency and the norms file stay on the unmasked forward. That pair of forwards
also writes results/<model>/<category>/rankings/rankings_<config name>[_<run-id>].json:
the baseline and ablated top-5 next tokens, the KL, and how each of those tokens
moved in rank. The rankings name is the config name, not the _ablate path name.

--store-acts also writes results/<model>/<category>/acts/acts_<name>.pt, and a
second file when the config has expert_path. mode "keep" writes
acts_<name>_keep.pt. mode "pathway" writes acts_<name>_pathway.pt. Any other
mode writes acts_<name>_ablate.pt. Each file holds the residual after every
decoder layer and, for a module-list model, f_j for the experts that ran, both
at the target position only. GPT-OSS stores the residual and records why the
expert vectors are absent. Saliency and norms are unchanged.

mode "pathway" reads expert_path as the only experts allowed at the final colon.
It always runs the full forward and that path, and writes
results/<model>/<category>/sets/pathway_<name>.json. error at each prompt and
decoder layer is ||h_full - h_pathway|| / (||h_full|| + 1e-8). mean_error is the
mean of those prompt values. --store-acts is not required for that JSON.

S_j = mean over tokens where expert j ran of g_j * ||f_j||_2.
g_j is the renormalized top-k gate, the weight OLMoE multiplies onto the expert output.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from MoE_control.expert_norms import ExpertNormRecorder
from MoE_control.loading import load_causal_lm
from MoE_control.registry import get_model_spec
from scripts.trials.run_experiment import (
    collect_rankings,
    last_token_expert_mask,
    print_mean_kl,
    print_ranking,
    rankings_document,
    rankings_out_path,
    run_experiment,
    write_rankings,
)


def target_position(ids, tokenizer, target):
    """Index of the last token that decodes to `target` (ignoring surrounding spaces), else None."""
    hits = [i for i, t in enumerate(ids) if tokenizer.decode([t]).strip() == target]
    return hits[-1] if hits else None


def layer_logits(rec):
    # Works with either hook: the transformers 5.x rewrite stores a dict with "logits";
    # the 4.x hook stores the router-logits tensor itself. Shape [n_tokens, num_experts].
    return rec["logits"] if isinstance(rec, dict) else rec


def path_at(trajectory, pos):
    """Full softmax at token `pos` for every MoE layer.

    all_probs is indexed by expert id and sums to ~1. It does not choose the top 8.
    The experts that ran are filled in from the GPU gate hook.
    """
    path = []
    for layer in sorted(trajectory):
        probs = torch.softmax(layer_logits(trajectory[layer])[pos].float(), dim=-1)
        path.append({
            "all_probs": [round(p, 5) for p in probs.tolist()],
        })
    return path


def _blank_acc(n_layers, num_experts):
    """Running sums for one saliency slice. Indexed by expert id."""
    return {
        "n_tokens": 0,
        "count": torch.zeros(n_layers, num_experts),
        "mass": torch.zeros(n_layers, num_experts),   # sum of g * ||f||
        "norm_sum": torch.zeros(n_layers, num_experts),
    }


def _observe(acc, layers, positions):
    """Add the top-k activations at `positions` into one slice."""
    if not positions:
        return
    acc["n_tokens"] += len(positions)
    index = torch.tensor(positions, dtype=torch.long)
    for layer_i, layer in enumerate(layers):
        experts = layer["experts"].index_select(0, index).reshape(-1).long()
        gates = layer["gates"].index_select(0, index).reshape(-1).float()
        norms = layer["norms"].index_select(0, index).reshape(-1).float()
        acc["count"][layer_i].index_add_(0, experts, torch.ones(experts.shape[0]))
        acc["mass"][layer_i].index_add_(0, experts, gates * norms)
        acc["norm_sum"][layer_i].index_add_(0, experts, norms)


def _slice_doc(acc):
    """JSON slice: S_j = mass / |X_j|. Never-fired experts get null scores."""
    layers = []
    for i in range(acc["count"].shape[0]):
        count, mass, norm_sum = acc["count"][i], acc["mass"][i], acc["norm_sum"][i]
        saliency, mean_norm = [], []
        for c, m, n in zip(count.tolist(), mass.tolist(), norm_sum.tolist()):
            if c == 0:
                saliency.append(None)
                mean_norm.append(None)
            else:
                saliency.append(round(m / c, 5))
                mean_norm.append(round(n / c, 5))
        layers.append({
            "layer": i,
            "activation_count": [int(c) for c in count.tolist()],
            "saliency": saliency,
            "mean_norm": mean_norm,
            "mass": [round(m, 5) for m in mass.tolist()],
        })
    return {"n_tokens": acc["n_tokens"], "layers": layers}


def _decoded_tokens(tokenizer, prompt, seq_len):
    """One decoded string per position. Must match the sequence the model just ran."""
    ids = tokenizer(prompt)["input_ids"]
    if len(ids) != seq_len:
        raise RuntimeError(
            f"tokenizer length {len(ids)} does not match recorded sequence {seq_len}: {prompt!r}"
        )
    return [tokenizer.decode([tid]) for tid in ids]


def _attach_target_norms(path, layers, pos):
    """Experts and norms are the GPU top-k, the ones that ran.

    weights are those experts' unnormalized softmax mass, read from all_probs by id.
    """
    if len(path) != len(layers):
        raise RuntimeError(f"{len(path)} logit layers but {len(layers)} GPU snapshots")
    for step, layer in zip(path, layers):
        experts = layer["experts"][pos].tolist()
        step["experts"] = experts
        step["norms"] = [round(float(v), 4) for v in layer["norms"][pos].tolist()]
        step["weights"] = [round(step["all_probs"][e], 4) for e in experts]


def _norms_row(prompt, tokens, layers):
    """One JSONL record: top-k id, renormalized gate, and L2 norm at every position."""
    return {
        "prompt": prompt,
        "tokens": tokens,
        "layers": [
            {
                "experts": layer["experts"].tolist(),
                "gates": [[round(float(g), 4) for g in row] for row in layer["gates"].tolist()],
                "norms": [[round(float(n), 4) for n in row] for row in layer["norms"].tolist()],
            }
            for layer in layers
        ],
    }


def expert_distributions(paths):
    """Per layer, three length-num_experts vectors (index = expert id), averaged over prompts:
      mean_prob:  average router probability given to each expert
      top1_rate:  fraction of prompts where the expert is the top-1 choice
      topk_rate:  fraction of prompts where the expert is among the k experts that run
    """
    n, n_layers = len(paths), len(paths[0])
    num_experts = len(paths[0][0]["all_probs"])
    out = []
    for l in range(n_layers):
        probs = torch.tensor([p[l]["all_probs"] for p in paths])           # [n, num_experts]
        top1 = torch.zeros(num_experts)
        topk = torch.zeros(num_experts)
        for p in paths:
            top1[p[l]["experts"][0]] += 1
            topk[p[l]["experts"]] += 1
        out.append({
            "layer": l,
            "mean_prob": [round(x, 5) for x in probs.mean(0).tolist()],
            "top1_rate": [round(x, 4) for x in (top1 / n).tolist()],
            "topk_rate": [round(x, 4) for x in (topk / n).tolist()],
        })
    return out


def summarize(paths):
    n, n_layers = len(paths), len(paths[0])
    per_layer = []
    for l in range(n_layers):
        top1 = Counter(p[l]["experts"][0] for p in paths)
        any_k = Counter(e for p in paths for e in p[l]["experts"])
        expert, count = top1.most_common(1)[0]
        per_layer.append({
            "layer": l,
            "modal_top1": expert,
            "top1_share": round(count / n, 3),       # 1.0 = every prompt agrees
            "top1_counts": top1.most_common(5),
            "topk_counts": any_k.most_common(10),
        })
    trajectories = Counter(tuple(p[l]["experts"][0] for l in range(n_layers)) for p in paths)
    return per_layer, [[list(t), c] for t, c in trajectories.most_common(5)]


def _token_row(tensor, pos):
    """Row `pos` from a (seq, ...) router tensor, or (batch, seq, ...) with batch 1."""
    if tensor.ndim >= 3:
        if tensor.shape[0] != 1:
            raise RuntimeError(f"expected batch size 1, got {tuple(tensor.shape)}")
        return tensor[0, pos]
    return tensor[pos]


def _collect_fused_paths(prompts, positions, results):
    """One path per prompt from a fused router.

    scores is already the dense routing weight (softmax over the selected k, 0
    elsewhere). indices is that top-k, highest logit first. There is no per-expert
    L2, so the path has experts and all_probs and no norms.
    """
    per_prompt = []
    for prompt, pos, record in zip(prompts, positions, results):
        path = []
        for layer in sorted(record["trajectory"]):
            rec = record["trajectory"][layer]
            scores = _token_row(rec["scores"], pos).float()
            indices = _token_row(rec["indices"], pos).tolist()
            path.append({
                "all_probs": [round(float(p), 5) for p in scores.tolist()],
                "experts": [int(e) for e in indices],
            })
        per_prompt.append({"prompt": prompt, "pos": pos, "path": path})
    return per_prompt


def _collect_paths(prompts, positions, results, snapshots):
    """One path per prompt: softmax at the target token, experts from the GPU top-k."""
    if len(snapshots) != len(results):
        raise RuntimeError(
            f"recorded {len(snapshots)} norm snapshots for {len(results)} prompts"
        )
    per_prompt = []
    for prompt, pos, record, layers in zip(prompts, positions, results, snapshots):
        path = path_at(record["trajectory"], pos)
        _attach_target_norms(path, layers, pos)
        per_prompt.append({"prompt": prompt, "pos": pos, "path": path})
    return per_prompt


def _path_document(model_id, name, run_id, target_token, per_prompt):
    """Path JSON. experts[0] at each layer is the top-1 expert that ran."""
    per_layer, trajectories = summarize([x["path"] for x in per_prompt])
    distributions = expert_distributions([x["path"] for x in per_prompt])
    return {
        "model_id": model_id,
        "name": name,
        "run_id": run_id,
        "target_token": target_token,
        "n_prompts": len(per_prompt),
        "expert_path_modal_top1": [[row["modal_top1"]] for row in per_layer],
        "per_layer": per_layer,
        "modal_trajectories": trajectories,
        "expert_distributions": distributions,
        "per_prompt": per_prompt,
    }, per_layer


def _print_top1(per_layer):
    print("layer  modal_top1  share")
    for row in per_layer:
        print(f"{row['layer']:>5}  {row['modal_top1']:>10}  {row['top1_share']:.2f}")


PATHWAY_EPS = 1e-8


def pathway_error(full: torch.Tensor, path: torch.Tensor, eps: float = PATHWAY_EPS) -> torch.Tensor:
    """Relative L2, [prompts, layers]. Both residuals are cast to float32 first."""
    if tuple(full.shape) != tuple(path.shape) or full.ndim != 3:
        raise SystemExit(
            f"residuals {tuple(full.shape)} and {tuple(path.shape)} do not match"
        )
    full_f = full.float()
    path_f = path.float()
    numer = torch.linalg.vector_norm(full_f - path_f, ord=2, dim=-1)
    denom = torch.linalg.vector_norm(full_f, ord=2, dim=-1) + eps
    return numer / denom


def pathway_document(model_id: str, full: torch.Tensor, path: torch.Tensor) -> dict:
    """One mean per decoder layer, and the relative error of every prompt."""
    error = pathway_error(full, path)
    layers = []
    for layer in range(error.shape[1]):
        values = error[:, layer]
        layers.append({
            "layer": layer,
            "mean_error": round(float(values.mean()), 6),
            "prompts": [
                {"prompt_idx": prompt, "error": round(float(values[prompt]), 6)}
                for prompt in range(values.shape[0])
            ],
        })
    return {"model_id": model_id, "eps": PATHWAY_EPS, "layers": layers}


def _write_pathway(path: Path, document: dict) -> None:
    """Print layer and mean_error, then write the JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1) + "\n")
    print(f"{'layer':>5}  {'mean_error':>10}")
    for layer in document["layers"]:
        print(f"{layer['layer']:5d}  {layer['mean_error']:10.6f}")
    print(path)


def self_check() -> None:
    """One prompt is half the full residual. The mean is the average of the two ratios."""
    full = torch.tensor([[[6.0, 0.0]], [[0.0, 4.0]]])
    path = torch.tensor([[[3.0, 0.0]], [[0.0, 0.0]]])
    raw = pathway_error(full, path)
    first = 3.0 / (6.0 + PATHWAY_EPS)
    if abs(float(raw[0, 0]) - first) > 1e-6:
        raise SystemExit(f"prompt ratio {float(raw[0, 0])} expected {first}")
    document = pathway_document("toy", full, path)
    layer = document["layers"][0]
    if layer["prompts"][0]["error"] != round(float(raw[0, 0]), 6):
        raise SystemExit(f"saved prompt error {layer['prompts'][0]}")
    if layer["mean_error"] != round(float(raw[:, 0].mean()), 6):
        raise SystemExit(f"mean {layer['mean_error']}")
    if document["eps"] != PATHWAY_EPS:
        raise SystemExit(f"eps {document['eps']}")
    print("self-check passed")


def _colon_residual(hidden_states, pos: int) -> torch.Tensor:
    """Decoder-layer outputs at `pos`, float32 [n_layers, hidden].

    hidden_states[0] is the token embedding. A logit lens reads the residual
    after each decoder layer, before the model's final RMSNorm.
    """
    if hidden_states is None or len(hidden_states) < 2:
        raise RuntimeError("output_hidden_states did not return decoder layers")
    rows = []
    for layer in hidden_states[1:]:
        if layer.ndim != 3:
            raise RuntimeError(
                f"expected hidden state [batch, seq, hidden], got {tuple(layer.shape)}"
            )
        if layer.shape[0] != 1:
            raise RuntimeError(f"expected batch size 1, got hidden state {tuple(layer.shape)}")
        rows.append(layer[0, pos].detach().float().cpu())
    return torch.stack(rows)


def _check_vector_norms(vectors: torch.Tensor, norms: torch.Tensor, prompt: str) -> None:
    """f_j has to be the vector whose L2 is already stored in the path snapshot."""
    got = torch.linalg.vector_norm(vectors.float(), ord=2, dim=-1)
    if not torch.allclose(got, norms.float(), rtol=1e-4, atol=1e-4):
        raise RuntimeError(f"expert vector L2 does not match recorded norms for {prompt!r}")


def _acts_document(
    model_id, name, run_id, target_token, condition, prompts, positions, spec,
    residual, expert_vectors, gates, shared_vectors, reason,
) -> dict:
    """One forward's colon activations. Tensors are float32."""
    document = {
        "model_id": model_id,
        "name": name,
        "run_id": run_id,
        "target_token": target_token,
        "condition": condition,
        "prompts": list(prompts),
        "positions": [int(pos) for pos in positions],
        "moe_layer_indices": [int(layer) for layer in spec["moe_layer_indices"]],
        "residual": residual,
        "expert_vectors": expert_vectors,
        "gates": gates,
        "shared_vectors": shared_vectors,
    }
    if reason is not None:
        document["expert_vectors_reason"] = reason
    return document


def _write_acts(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(document, path)
    print(f"acts -> {path}")


def output_dirs(config_path: str) -> dict[str, Path]:
    """Folders for one config: results/<model>/<category>/{paths,saliency,norms}.

    The config lives at configs/<model>/<category>/<file>.json.
    configs/olmoe/colon/foo.json writes under results/olmoe/colon/.
    A file sitting directly in configs/ uses results/misc/.
    """
    path = Path(config_path)
    category = path.parent.name
    model = path.parent.parent.name
    if category == "configs":
        base = Path("results") / "misc"
    elif model == "configs":
        raise ValueError(
            f"{config_path} is missing a model folder. "
            "Use configs/<model>/<category>/<file>.json, for example configs/olmoe/colon/foo.json."
        )
    else:
        base = Path("results") / model / category
    dirs = {kind: base / kind for kind in ("paths", "saliency", "norms")}
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)
    return dirs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/olmoe/colon/type_annotation_test.json")
    # Appended to the config name so a second run does not overwrite the first.
    parser.add_argument("--run-id", default=None)
    # Colon residual and selected expert vectors. Off so a normal path run
    # does not write the hidden-size tensors.
    parser.add_argument("--store-acts", action="store_true")
    parser.add_argument("--self-check", action="store_true")

    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    with open(args.config) as f:
        cfg = json.load(f)

    # pathway names the experts that may run. The second forward needs that list.
    mode = cfg.get("mode", "ablate")
    if mode == "pathway" and not cfg.get("expert_path"):
        sys.exit("pathway mode needs expert_path, one list of expert ids per layer")
    # The relative error needs both colon residuals. Expert vectors stay on --store-acts.
    save_residual = args.store_acts or mode == "pathway"

    # "type_annotation" with --run-id colons_full becomes type_annotation_colons_full.
    name = cfg.get("name", Path(args.config).stem)
    if args.run_id:
        name = f"{name}_{args.run_id}"

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = load_causal_lm(cfg["model_id"])
    spec = get_model_spec(cfg["model_id"])

    # Keep only prompts where the target is its own token; report the rest.
    prompts, positions = [], []
    for p in cfg["prompts"]:
        ids = tokenizer(p)["input_ids"]
        pos = target_position(ids, tokenizer, cfg["target_token"])
        if pos is None:
            print(f"SKIP (target not a standalone token): {p!r} -> {tokenizer.convert_ids_to_tokens(ids)}")
            continue
        if pos != len(ids) - 1:
            print(f"NOTE target is not the last token, reading position {pos}: {p!r}")
        prompts.append(p)
        positions.append(pos)
    if not prompts:
        sys.exit("No usable prompts.")

    # Fused experts (GPT-OSS) have no per-expert module, so there is no L2 to record.
    # The router wrapper in PathController stores scores and indices instead.
    fused = spec.get("experts_style", "modulelist") == "fused"
    # Expert hooks fill a buffer during the forward. on_forward copies it out
    # before the next prompt overwrites those tensors. The list is swapped
    # between the baseline pass and the ablation pass.
    recorder = None if fused else ExpertNormRecorder(
        model, cfg["model_id"], store_vectors=args.store_acts,
    )
    captured = {"snapshots": []}
    # Colon slices for --store-acts. Cleared after each forward is written.
    act_rows = {"residual": [], "expert_vectors": [], "gates": [], "shared": []}
    act_i = {"i": 0, "checked": False}

    def on_forward(record):
        i = act_i["i"]
        act_i["i"] += 1
        pos = positions[i]
        snap = None
        if recorder is not None:
            # Routing was saved on GPU in the gate hook. The trajectory copy is not used.
            snap = recorder.snapshot()
            captured["snapshots"].append(snap)
        if not save_residual:
            return
        hidden_states = record.pop("hidden_states", None)
        if hidden_states is None:
            raise RuntimeError("the forward did not return decoder hidden states")
        # Keep the target position only. The rest of the sequence is not saved.
        act_rows["residual"].append(_colon_residual(hidden_states, pos))
        if not args.store_acts or fused or snap is None:
            return
        vecs, gates, norms, shared = [], [], [], []
        for layer in snap:
            if "vectors" not in layer:
                raise RuntimeError("store_vectors did not return expert outputs")
            vecs.append(layer.pop("vectors"))
            gates.append(layer["gates"])
            norms.append(layer["norms"])
            if "shared" in layer:
                shared.append(layer.pop("shared"))
        if shared and len(shared) != len(vecs):
            raise RuntimeError("shared MLP output is missing for a MoE layer")
        # One prompt is enough to confirm the scatter matches the L2 already saved.
        if not act_i["checked"]:
            _check_vector_norms(torch.stack(vecs), torch.stack(norms), prompts[i])
            act_i["checked"] = True
        act_rows["expert_vectors"].append(torch.stack([vec[pos].float() for vec in vecs]))
        act_rows["gates"].append(torch.stack([gate[pos].float() for gate in gates]))
        if shared:
            act_rows["shared"].append(torch.stack([row[pos].float() for row in shared]))

    def after_attach():
        if recorder is None:
            return
        # PathController is already hooked. Registering second means this gate
        # hook sees the logits returned to the MoE block, including -1e9 ablation.
        recorder.attach()

    def flush_acts(condition, stem, acts_dir):
        """Write this forward's colon tensors and drop them before the next pass."""
        if not args.store_acts:
            return
        if len(act_rows["residual"]) != len(prompts):
            raise RuntimeError(
                f"saved {len(act_rows['residual'])} residuals for {len(prompts)} prompts"
            )
        residual = torch.stack(act_rows["residual"])
        n_decoder = getattr(model.config, "num_hidden_layers", None)
        if n_decoder is not None and residual.shape[1] != n_decoder:
            raise RuntimeError(
                f"saved {residual.shape[1]} decoder layers, config says {n_decoder}"
            )
        if fused:
            expert_vectors = None
            gates = None
            shared_vectors = None
            reason = "fused experts do not expose per-expert outputs"
        else:
            if len(act_rows["expert_vectors"]) != len(prompts):
                raise RuntimeError(
                    f"saved {len(act_rows['expert_vectors'])} expert-vector rows "
                    f"for {len(prompts)} prompts"
                )
            expert_vectors = torch.stack(act_rows["expert_vectors"])
            gates = torch.stack(act_rows["gates"])
            shared_vectors = (
                torch.stack(act_rows["shared"]) if act_rows["shared"] else None
            )
            reason = None
        _write_acts(
            acts_dir / f"acts_{stem}.pt",
            _acts_document(
                cfg["model_id"], stem, args.run_id, cfg["target_token"], condition,
                prompts, positions, spec, residual, expert_vectors, gates,
                shared_vectors, reason,
            ),
        )
        for rows in act_rows.values():
            rows.clear()
        act_i["i"] = 0
        act_i["checked"] = False

    # Fused models have no expert hook. The callback still runs when the
    # residual is being saved.
    watch = None if fused and not save_residual else on_forward

    def stacked_colon(rows):
        """Colon residuals for this forward, [prompts, decoder layers, hidden]."""
        if len(rows) != len(prompts):
            raise RuntimeError(
                f"saved {len(rows)} residuals for {len(prompts)} prompts"
            )
        residual = torch.stack(rows)
        n_decoder = getattr(model.config, "num_hidden_layers", None)
        if n_decoder is not None and residual.shape[1] != n_decoder:
            raise RuntimeError(
                f"saved {residual.shape[1]} decoder layers, config says {n_decoder}"
            )
        return residual

    try:
        results = run_experiment(
            model, tokenizer, cfg["model_id"],
            prompts=prompts,
            conditions={"baseline": lambda seq_len, run_idx: None},
            generate=False,
            on_forward=watch,
            after_attach=None if fused else after_attach,
            output_hidden_states=save_residual,
        )["baseline"]

        dirs = output_dirs(args.config)
        if fused:
            per_prompt = _collect_fused_paths(prompts, positions, results)
        else:
            baseline_snaps = captured["snapshots"]
            n_layers = len(spec["moe_layer_indices"])
            num_experts = spec["num_experts"]
            all_acc = _blank_acc(n_layers, num_experts)
            target_acc = _blank_acc(n_layers, num_experts)
            per_prompt = _collect_paths(prompts, positions, results, baseline_snaps)
            norm_rows = []
            for p, layers in zip(prompts, baseline_snaps):
                tokens = _decoded_tokens(tokenizer, p, layers[0]["experts"].shape[0])
                # Whole sequence, and the positions that are the target token (any colon, not only the last).
                _observe(all_acc, layers, list(range(len(tokens))))
                target_at = [i for i, tok in enumerate(tokens) if tok.strip() == cfg["target_token"]]
                _observe(target_acc, layers, target_at)
                norm_rows.append(_norms_row(p, tokens, layers))
        out, per_layer = _path_document(
            cfg["model_id"], name, args.run_id, cfg["target_token"], per_prompt,
        )
        # Same model/category folders the moved files already use, so a new run
        # lands next to the older one for this config.
        out_path = dirs["paths"] / f"paths_{out['name']}.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\n{len(per_prompt)} prompts -> {out_path}")

        if fused:
            print("saliency and norms skipped: fused experts do not expose per-expert L2")
        else:
            # S_j per expert. all_tokens uses every position; target_token keeps only
            # positions whose decoded text strips to the config target (the colon).
            # n_tokens sits once on each slice so a holistic mean is mass / n_tokens.
            # Saliency stays on this unmasked forward. The ablation pass records
            # who ran after the mask, which is a different question.
            saliency = {
                "model_id": out["model_id"],
                "name": out["name"],
                "run_id": args.run_id,
                "target_token": out["target_token"],
                "n_prompts": out["n_prompts"],
                "gate": "renormalized_topk",
                "slices": {
                    "all_tokens": _slice_doc(all_acc),
                    "target_token": _slice_doc(target_acc),
                },
            }
            saliency_path = dirs["saliency"] / f"saliency_{out['name']}.json"
            with open(saliency_path, "w") as f:
                json.dump(saliency, f, indent=1)

            norms_path = dirs["norms"] / f"norms_{out['name']}.jsonl"
            with open(norms_path, "w") as f:
                for row in norm_rows:
                    f.write(json.dumps(row) + "\n")
            print(f"saliency -> {saliency_path}")
            print(f"norms -> {norms_path}")
        _print_top1(per_layer)
        # Stack before flush_acts clears the rows. pathway compares this to the second forward.
        full_residual = stacked_colon(act_rows["residual"]) if mode == "pathway" else None
        flush_acts("baseline", out["name"], dirs["paths"].parent / "acts")
        if mode == "pathway" and not args.store_acts:
            act_rows["residual"].clear()
            act_i["i"] = 0
            act_i["checked"] = False

        # Colon configs have no expert_path and stop here. Ablation configs
        # run the same last-token mask as the KL logs and save that route.
        if cfg.get("expert_path"):
            captured["snapshots"] = []
            act_i["i"] = 0
            act_i["checked"] = False

            def ablate_mask(input_ids, run_idx):
                return last_token_expert_mask(
                    input_ids,
                    tokenizer,
                    spec,
                    cfg["target_token"],
                    cfg["expert_path"],
                    model.device,
                )

            ablate_results = run_experiment(
                model, tokenizer, cfg["model_id"],
                prompts=prompts,
                conditions={"ablate": ablate_mask},
                mode=mode,
                generate=False,
                on_forward=watch,
                after_attach=None if fused else after_attach,
                output_hidden_states=save_residual,
            )["ablate"]
            if fused:
                ablate_per_prompt = _collect_fused_paths(prompts, positions, ablate_results)
            else:
                ablate_per_prompt = _collect_paths(
                    prompts, positions, ablate_results, captured["snapshots"],
                )
            ablate_name = f"{name}_ablate"
            ablate_out, ablate_per_layer = _path_document(
                cfg["model_id"], ablate_name, args.run_id, cfg["target_token"], ablate_per_prompt,
            )
            # Marks this file as the post-mask route. Plot scripts ignore the extra key.
            ablate_out["condition"] = "ablate"
            ablate_path = dirs["paths"] / f"paths_{ablate_name}.json"
            with open(ablate_path, "w") as f:
                json.dump(ablate_out, f, indent=1)
            print(f"\nablate {len(ablate_per_prompt)} prompts -> {ablate_path}")
            _print_top1(ablate_per_layer)
            if mode == "pathway":
                document = pathway_document(
                    cfg["model_id"], full_residual, stacked_colon(act_rows["residual"]),
                )
                _write_pathway(dirs["paths"].parent / "sets" / f"pathway_{name}.json", document)
            # keep and pathway name the allowed experts. The acts file is that forward.
            if mode == "keep":
                flush_acts("keep", f"{name}_keep", dirs["paths"].parent / "acts")
            elif mode == "pathway":
                flush_acts("pathway", f"{name}_pathway", dirs["paths"].parent / "acts")
            else:
                flush_acts("ablate", ablate_out["name"], dirs["paths"].parent / "acts")

            # Both forwards already stored next-token logits. Write the same
            # rankings file run_experiment writes, and print the rank moves.
            # `name` may already end with _<run-id>; the rankings file takes the
            # config name and the run id separately so the job id is not doubled.
            rank_rows, raw_kls = collect_rankings(
                tokenizer, prompts, results, ablate_results,
            )
            for record in rank_rows:
                print_ranking(record)
            mean_kl = print_mean_kl(raw_kls)
            config_name = cfg.get("name", Path(args.config).stem)
            write_rankings(
                rankings_out_path(args.config, config_name, args.run_id),
                rankings_document(
                    cfg["model_id"], config_name, args.run_id, rank_rows, mean_kl,
                ),
            )
    finally:
        if recorder is not None:
            recorder.detach()


if __name__ == "__main__":
    main()
