"""Fit Qwen type-colon paths on one group split and write jobs for the other."""
import json
import random
from collections import Counter
from pathlib import Path

from MoE_control.registry import get_model_spec
from scripts.analysis.archive import read
from scripts.analysis.groups import split_halves, type_group_keys
from scripts.analysis.compute_utility_paths import layer_summary


def fit_paths(greedy, routes, train, spec, epsilon):
    # Utility, modal top-1 and mean gate weight are fitted on the same prompts.
    k = spec["top_k"]
    paths = {f"keep_m{m}": [] for m in range(1, k + 1)}
    paths.update(keep_consensus=[], keep_modal=[], keep_gate=[])
    for i, layer in enumerate(greedy):
        subset = {"layer": i, "prompts": [layer["prompts"][j] for j in train]}
        summary = layer_summary(subset, epsilon, "median", False)
        order = [e["expert"] for e in summary["top_experts"]]
        paths["keep_consensus"].append(summary["consensus_set"])
        wins, mass = Counter(), Counter()
        for j in train:
            step = routes[j]["path"][i]
            ids = step["experts"]
            wins[ids[0]] += 1
            # Saved probabilities are pre-renormalization. Inactive IDs contribute zero.
            total = sum(step["all_probs"][e] for e in ids)
            for e in ids:
                mass[e] += step["all_probs"][e] / total
        paths["keep_modal"].append([min(wins, key=lambda e: (-wins[e], e))])
        gate_order = sorted(mass, key=lambda e: (-mass[e], e))
        paths["keep_gate"].append(gate_order[:summary["m_l"]])
        # Where positive utility runs out, break zero-utility ties by training gate mass.
        if len(order) < k:
            print(f"Layer {i}: {len(order)} positive utilities, extending by training gate mass")
            order += [e for e in gate_order if e not in order]
        for m in range(1, k + 1):
            paths[f"keep_m{m}"].append(order[:m])

    # Reuse the identical experts for the keep and block comparisons.
    for seed in (0, 1, 2):
        rng = random.Random(seed)
        paths[f"keep_random{seed}"] = [rng.sample(range(spec["num_experts"]), len(ids))
                                         for ids in paths["keep_consensus"]]
    for label in ("consensus", "gate", "random0", "random1", "random2"):
        paths[f"ablate_{label}"] = paths[f"keep_{label}"]
    return paths


def main():
    root = Path("configs/qwen3_30b")
    results = Path("data/qwen3_30b/colon")
    cfg = read(root / "colon/type_annotation_test.json")
    plan = read(root / "ablate/ablate_type_factorial_00.json")["factorial"]
    spec = get_model_spec(cfg["model_id"])
    prompts = cfg["prompts"]
    greedy = read(results / "sets/greedy_type_annotation_9193337.json.gz")
    routes = read(results / "paths/paths_type_annotation_9047378.json.gz")
    # Greedy rows are positional. Verify the clean expert set at every prompt and layer.
    if not (cfg["model_id"] == routes["model_id"] == greedy["model_id"]):
        raise ValueError("Checkpoint mismatch")
    layers, rows = greedy["layers"], routes["per_prompt"]
    if len(layers) != len(spec["moe_layer_indices"]) or [r["prompt"] for r in rows] != prompts:
        raise ValueError("Prompt or layer mismatch")
    if len(set(prompts)) != len(prompts):
        raise ValueError("Duplicate prompt")
    for i, layer in enumerate(layers):
        for j, (p, row) in enumerate(zip(layer["prompts"], rows, strict=True)):
            if layer["layer"] != i or set(p["sets"][-1]["experts"]) != set(row["path"][i]["experts"]):
                raise ValueError(f"Clean path mismatch at prompt {j}, layer {i}")

    halves, groups = split_halves(prompts, type_group_keys, 0)
    out = root / "heldout"
    out.mkdir(exist_ok=True)
    for fold, selected in enumerate(halves):
        train = [i for i, p in enumerate(prompts) if p in selected]
        test = [p for p in prompts if p not in selected]
        paths = fit_paths(layers, rows, train, spec, plan["epsilon"])
        # Keep each job close to the pilot's number of forwards.
        for part in range(3):
            name = f"rq1_type_fold{fold}_part{part}"
            job = dict(name=name, model_id=cfg["model_id"], target_token=":", fold=fold,
                       epsilon=plan["epsilon"], type_tokens=plan["type_tokens"],
                       prompts=test[part::3], colon_paths=paths)
            dest = out / f"{name}.json"
            dest.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n")
            print(dest, len(job["prompts"]), "prompts,", len(job["prompts"]) * (1 + len(paths)), "forwards")
    print(groups, "groups")


if __name__ == "__main__":
    main()
