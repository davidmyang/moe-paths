# AI GENERATED CODE
"""Greedy residual sets from one unablated acts file.

Each prompt and layer gets the sets of size 1..k. Size m is the m experts
that, added greedily, leave the smallest relative L2 residual. The search
uses only the experts that ran. It does not load the model.

    uv run python -m scripts.analysis.greedy_residual_sets \
        --acts results/olmoe/colon/acts/acts_type_annotation_9189931.pt \
        --paths results/olmoe/colon/paths/paths_type_annotation_9189931.json \
        --out results/olmoe/colon/sets/greedy_type_annotation_9189931.json

--paths must be the path file from the same run. The acts file stores the
expert vectors and gates, not the expert ids, and the two files share slot order.
"""

import argparse
import json
from pathlib import Path

import torch


def greedy_sets(v, y, ids):
    """One prompt at one layer.

    v is [k, hidden], the weighted expert outputs g_j f_j. y is [hidden], their
    sum. ids is [k]. Subtraction and the norm run in float32. Each set is a
    prefix of the greedy order. residual_error is the fraction of y still
    missing after that prefix.
    """
    v = v.float()
    residual_target = y.float()
    denom = residual_target.norm() + 1e-8
    remaining = list(range(v.shape[0]))
    chosen = []
    built = torch.zeros_like(residual_target)
    sets = []
    for n in range(1, v.shape[0] + 1):
        best_j, best_err = None, None
        for j in remaining:
            err = (residual_target - (built + v[j])).float().norm() / denom
            if best_err is None or err < best_err:
                best_j, best_err = j, err
        chosen.append(best_j)
        built = built + v[best_j]
        remaining.remove(best_j)
        sets.append({
            "n": n,
            "experts": [int(ids[j]) for j in chosen],
            "residual_error": round(float(best_err), 6),
        })
    return sets


def _expert_ids(paths: dict) -> tuple[list[str], torch.Tensor]:
    """Prompt list and expert ids [prompts, layers, k] from a path JSON."""
    rows = paths["per_prompt"]
    prompts = [row["prompt"] for row in rows]
    ids = torch.tensor([
        [step["experts"] for step in row["path"]] for row in rows
    ], dtype=torch.long)
    return prompts, ids


def build_document(acts: dict, paths: dict, acts_path: str, paths_path: str) -> dict:
    """Greedy sets for every prompt and MoE layer."""
    prompts, ids = _expert_ids(paths)
    if prompts != acts["prompts"]:
        raise SystemExit("path prompts and acts prompts differ")
    weighted = acts["gates"].float().unsqueeze(-1) * acts["expert_vectors"].float()
    full = weighted.sum(dim=2)
    n_prompts, n_layers, k, _ = weighted.shape
    if tuple(ids.shape) != (n_prompts, n_layers, k):
        raise SystemExit(
            f"expert ids {tuple(ids.shape)} do not match vectors {(n_prompts, n_layers, k)}"
        )
    layers = []
    for layer in range(n_layers):
        rows = []
        for n in range(n_prompts):
            rows.append({
                "sets": greedy_sets(weighted[n, layer], full[n, layer], ids[n, layer]),
            })
        layers.append({"layer": layer, "prompts": rows})
    return {
        "model_id": acts["model_id"],
        "run_id": acts.get("run_id"),
        "acts": acts_path,
        "paths": paths_path,
        "layers": layers,
    }


def self_check() -> None:
    """Two orthogonal experts. The second set must explain the whole output."""
    v = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    y = v.sum(dim=0)
    sets = greedy_sets(v, y, torch.tensor([4, 9]))
    if [row["n"] for row in sets] != [1, 2]:
        raise SystemExit(f"sizes {sets}")
    if abs(sets[0]["residual_error"] - 0.707107) > 1e-5:
        raise SystemExit(f"first residual {sets[0]['residual_error']}")
    if sets[1]["experts"] != [4, 9] and sets[1]["experts"] != [9, 4]:
        raise SystemExit(f"order {sets[1]['experts']}")
    if sets[1]["residual_error"] != 0.0:
        raise SystemExit(f"full residual {sets[1]['residual_error']}")
    print("self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Greedy residual sets from an unablated acts file and its path JSON.",
    )
    parser.add_argument("--acts", help="acts_<name>.pt from --store-acts")
    parser.add_argument("--paths", help="paths_<name>.json from the same run")
    parser.add_argument("--out", help="JSON path for the sets")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not args.acts or not args.paths or not args.out:
        raise SystemExit("pass --acts, --paths, and --out")
    acts = torch.load(args.acts, weights_only=False)
    paths = json.loads(Path(args.paths).read_text())
    document = build_document(acts, paths, args.acts, args.paths)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
