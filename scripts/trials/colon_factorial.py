"""Within-prompt colon ablations for run_experiment's factorial configs."""
import random
from statistics import mean

import torch

from MoE_control.controller import PathController
from MoE_control.expert_norms import ExpertNormRecorder
from scripts.analysis.greedy_residual_sets import greedy_sets
from scripts.trials.run_experiment import kl_baseline_to_ablated


def x_mask(seq_len, pos, num_layers, num_experts, expert_path) -> torch.Tensor:
    """Boolean mask (1, seq, layers, experts). True only at `pos` for the named ids.

    An empty layer list stays all False, so that layer is left dynamic.
    """
    if not 0 <= pos < seq_len:
        raise ValueError(f"position {pos} is outside sequence length {seq_len}")
    if len(expert_path) != num_layers:
        raise ValueError(
            f"expert path has {len(expert_path)} layers, registry has {num_layers}"
        )
    mask = torch.zeros((1, seq_len, num_layers, num_experts), dtype=torch.bool)
    for layer, ids in enumerate(expert_path):
        if not ids:
            continue
        ids = [int(expert) for expert in ids]
        if any(expert < 0 or expert >= num_experts for expert in ids):
            raise ValueError(f"layer {layer} names an expert outside 0..{num_experts - 1}")
        mask[0, pos, layer, ids] = True
    return mask


def token_ids(tokenizer, pieces):
    ids = {}
    for piece in pieces:
        tokens = tokenizer.encode(piece, add_special_tokens=False)
        if len(tokens) != 1 or tokenizer.decode(tokens) != piece:
            raise ValueError(f"Expected one exact token for {piece!r}, got {tokens}")
        ids[piece] = tokens[0]
    return ids


def score(logits, base, tokenizer, pieces):
    # Gather before rounding or top-5 truncation. Space is never counted as a type.
    probs = logits.float().softmax(-1)
    values, ids = probs.topk(5)
    result = {
        "kl": kl_baseline_to_ablated(base, logits),
        "top5": [[tokenizer.decode([i]), p] for i, p in zip(ids.tolist(), values.tolist())],
    }
    if pieces:
        token_probs = {t: float(probs[i]) for t, i in pieces.items()}
        result.update(
            token_probs=token_probs,
            space=token_probs[" "],
            digits=sum(token_probs[t] for t in "0123456789"),
            types=sum(v for t, v in token_probs.items() if t.startswith(" ") and t != " "),
        )
    return result


@torch.inference_mode()
def evaluate(model, tokenizer, steer, spec, rows, paths, pieces=None):
    records = []
    for index, row in enumerate(rows):
        ids = tokenizer(row["prompt"], return_tensors="pt")["input_ids"].to(model.device)
        pos = row["pos"]

        def forward():
            return model(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()

        steer.set_mask(None)
        base = forward()
        scores = {"baseline": score(base, base, tokenizer, pieces)}
        for name, path in paths.items():
            # run_heldout validates the keep/ablate prefixes and path widths.
            steer.mode = "ablate" if name.startswith("ablate_") else "keep"
            mask = x_mask(ids.shape[1], pos, len(spec["moe_layer_indices"]),
                          spec["num_experts"], path)
            steer.set_mask(mask.to(model.device))
            logits = forward()
            scores[name] = score(logits, base, tokenizer, pieces)
            scores[name]["top1_retained"] = bool(logits.argmax() == base.argmax())
        records.append({**row, "scores": scores})
        if (index + 1) % 20 == 0:
            print(f"{index + 1}/{len(rows)} prompts", flush=True)
    return records


def clean_paths(snapshot, prompt, plan):
    """Freeze the target IDs and their clean gate mass across all region masks."""
    paths = {m: [] for m in plan["methods"]}
    if plan.get("gate_control"):
        paths["GM"] = []
    if plan.get("saliency_control"):
        paths["SM"] = []
    masses = {m: [] for m in paths}
    for i, layer in enumerate(snapshot):
        ids = layer["experts"][-1]
        gates = layer["gates"][-1].float()
        # DeepSeek shared experts remain live outside the routed sum.
        weighted = gates[:, None] * layer["vectors"][-1].float()
        saliency = weighted.norm(dim=-1)
        prefixes = greedy_sets(weighted, weighted.sum(0), ids)
        fm = next(p["experts"] for p in prefixes if p["residual_error"] <= plan["epsilon"])
        # Seed by prompt so sharding or retrying a job cannot change the control.
        rng = random.Random(f"{plan['seed']}|{prompt}|{i}")
        selected = {
            "R1": [int(ids[gates.argmax()])],
            "S1": [int(ids[saliency.argmax()])],
            "F1": prefixes[0]["experts"],
            "FM": fm,
            "RM": rng.sample(ids.tolist(), len(fm)),
            # Match FM's count on this exact prompt/layer. Preserve slot order on ties.
            "GM": ids[gates.argsort(descending=True, stable=True)[:len(fm)]].tolist(),
            "SM": ids[saliency.argsort(descending=True, stable=True)[:len(fm)]].tolist(),
        }
        weights = dict(zip(ids.tolist(), gates.tolist()))
        for method in paths:
            paths[method].append(selected[method])
            masses[method].append(sum(weights[j] for j in selected[method]))
    return paths, masses


@torch.inference_mode()
def run_factorial(cfg, model, tokenizer, spec, run_id):
    plan = cfg["factorial"]
    indices = list(spec["moe_layer_indices"])
    n = len(indices)
    if spec["slug"] not in ("qwen3_30b", "olmoe", "deepseek_moe_16b") or cfg["mode"] != "ablate" or cfg["target_token"] != ":":
        raise ValueError("Expected a Qwen3-30B, OLMoE or DeepSeek-MoE-16B colon ablation")
    if plan["spans"] != ["E", "M", "L", "EM", "ML", "EL", "EML"]:
        raise ValueError("Use all three single regions before their unions")
    # Keep early and late symmetric. The middle absorbs OLMoE's extra layer.
    third = n // 3
    labels = ["E"] * third + ["M"] * (n - 2 * third) + ["L"] * third
    colon = token_ids(tokenizer, [":"])[":"]
    pieces = token_ids(tokenizer, plan["type_tokens"] + [" "] + list("0123456789"))
    steer = PathController(model, mode="ablate")
    recorder = ExpertNormRecorder(model, cfg["model_id"], store_vectors=True)
    layers = model.get_submodule(spec["layers_attr"])
    handles, states, rows = [], [], []

    def capture(module, inputs, output):
        # Capture block outputs before the model's final RMS normalization.
        hidden = output[0] if isinstance(output, tuple) else output
        states.append(hidden[0, -1].detach().cpu().clone())

    def forward(inputs, mask):
        states.clear()
        steer.set_mask(mask)
        out = model(**inputs, use_cache=False)
        return out.logits[0, -1].float().cpu(), torch.stack(states).float()

    try:
        steer.attach(cfg["model_id"])
        for index in indices:
            handles.append(layers[index].register_forward_hook(capture))

        for prompt in cfg["prompts"]:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            length = inputs["input_ids"].shape[1]
            if int(inputs["input_ids"][0, -1]) != colon:
                raise ValueError(f"Expected an exact final colon in {prompt!r}")
            try:
                recorder.attach()
                base, clean = forward(inputs, None)
                paths, masses = clean_paths(recorder.snapshot(), prompt, plan)
            finally:
                recorder.detach()

            scores = {"baseline": score(base, base, tokenizer, pieces)}
            clean_norm = clean.norm(dim=-1)
            for method, path in paths.items():
                singles = {}
                # Both width-matched controls use the full path only.
                control = method in ("GM", "SM")
                for span in (["EML"] if control else plan["spans"]):
                    selected = [ids if r in span else [] for ids, r in zip(path, labels)]
                    mask = x_mask(length, length - 1, n, spec["num_experts"], selected)
                    logits, hidden = forward(inputs, mask.to(model.device))
                    result = score(logits, base, tokenizer, pieces)
                    delta = (hidden - clean).norm(dim=-1)
                    result.update(
                        top1_retained=bool(logits.argmax() == base.argmax()),
                        absolute_l2=delta.tolist(),
                        relative_l2=(delta / (clean_norm + 1e-8)).tolist(),
                    )
                    # Compare distributions after adding individual logit shifts.
                    if len(span) == 1:
                        singles[span] = logits - base
                    elif not control:
                        predicted = base + sum(singles[r] for r in span)
                        result["kl_to_additive"] = kl_baseline_to_ablated(logits, predicted)
                    scores[f"{method}_{span}"] = result
            rows.append(dict(prompt=prompt, paths=paths, clean_gate_mass=masses,
                             clean_l2=clean_norm.tolist(), scores=scores))
            print(f"{cfg['name']} {len(rows)}/{len(cfg['prompts'])}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
        steer.detach()

    summary = {}
    for key, example in rows[0]["scores"].items():
        summary[key] = {
            field: mean(row["scores"][key][field] for row in rows)
            for field in ("kl", "types", "top1_retained", "kl_to_additive") if field in example
        }
    return dict(model_id=cfg["model_id"], name=cfg["name"], run_id=run_id,
                factorial=plan, layer_indices=indices, regions=labels,
                n_prompts=len(rows), means=summary, prompts=rows)


def run_heldout(cfg, model, tokenizer, spec, run_id):
    """Share one clean forward across all fixed paths fitted on the opposite fold."""
    if spec["slug"] != "qwen3_30b" or cfg["target_token"] != ":":
        raise ValueError("Expected a Qwen type-colon evaluation")
    colon = token_ids(tokenizer, [":"])[":"]
    rows = []
    for prompt in cfg["prompts"]:
        ids = tokenizer(prompt)["input_ids"]
        if ids[-1] != colon:
            raise ValueError(f"Expected an exact final colon in {prompt!r}")
        rows.append(dict(prompt=prompt, pos=len(ids) - 1))
    paths = cfg["colon_paths"]
    for name, path in paths.items():
        if not name.startswith(("keep_", "ablate_")):
            raise ValueError(f"Unknown condition {name}")
        if any(not 1 <= len(set(ids)) == len(ids) <= spec["top_k"] for ids in path):
            raise ValueError(f"Invalid expert set in {name}")
        x_mask(1, 0, len(spec["moe_layer_indices"]), spec["num_experts"], path)
    steer = PathController(model, mode="keep")
    try:
        steer.attach(cfg["model_id"])
        records = evaluate(model, tokenizer, steer, spec, rows, paths,
                           token_ids(tokenizer, cfg["type_tokens"] + [" "] + list("0123456789")))
    finally:
        steer.detach()
    return dict(model_id=cfg["model_id"], name=cfg["name"], run_id=run_id,
                fold=cfg["fold"], colon_paths=paths, n_prompts=len(records), prompts=records)
