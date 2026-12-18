# AI GENERATED CODE
"""Per-prompt faithful paths, expert utility, and a consensus set per layer.

The input is the JSON from greedy_residual_sets. Each layer holds every prompt,
and each prompt holds sets of size 1..k with the expert ids and the residual
error left after that prefix. This script does not load the model.

For one epsilon, the faithful set of a prompt is the smallest prefix whose
residual error is at most epsilon. A prompt that never gets there keeps the
full set of experts that ran, and is marked unmet.

    uv run python -m scripts.analysis.compute_utility_paths \
        --greedy-json results/olmoe/colon/sets/greedy_type_annotation_9189931.json \
        --eps 0.2 \
        --out results/olmoe/colon/sets/utility_type_annotation_9189931.json

U_l(e) is the fraction of prompts whose faithful set contains expert e.
The consensus set is the m_l experts with the highest utility. m_l is the
median or the mode of those set sizes. --filter-unmet drops prompts that
missed epsilon from both the utility and m_l.

--by-prompt joins the path JSON recorded in the greedy file. The key is the
word when that row has one, otherwise the prompt. expert_path is that token's
epsilon prefix at each MoE layer. Pass --paths to name a different path JSON.
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def _residual(row: dict) -> float:
    """The greedy JSON stores residual_error. Accept residual too."""
    if "residual_error" in row:
        return float(row["residual_error"])
    return float(row["residual"])


def select_set(sets: list[dict], eps: float) -> dict:
    """Smallest prefix at or under eps. The full set if none qualifies."""
    ordered = sorted(sets, key=lambda row: int(row["n"]))
    if not ordered:
        raise ValueError("a prompt has no sets")
    for row in ordered:
        if _residual(row) <= eps:
            return {
                "n": int(row["n"]),
                "residual": _residual(row),
                "met_eps": True,
                "experts": [int(expert) for expert in row["experts"]],
            }
    last = ordered[-1]
    return {
        "n": int(last["n"]),
        "residual": _residual(last),
        "met_eps": False,
        "experts": [int(expert) for expert in last["experts"]],
    }


def _median_width(widths: list[int]) -> int:
    """Median set size, rounded half up to an integer."""
    ordered = sorted(widths)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        value = float(ordered[mid])
    else:
        value = (ordered[mid - 1] + ordered[mid]) / 2
    return int(value + 0.5)


def _mode_width(widths: list[int]) -> int:
    """Most common set size. A tie keeps the smaller size."""
    counts = Counter(widths)
    best = max(counts.values())
    return min(width for width, count in counts.items() if count == best)


def _utility(chosen: list[dict]) -> list[tuple[int, float]]:
    """Experts sorted by utility descending, then by expert id ascending."""
    if not chosen:
        return []
    counts = Counter(expert for row in chosen for expert in row["experts"])
    n = len(chosen)
    ranked = sorted(counts.items(), key=lambda item: (-item[1] / n, item[0]))
    return [(expert, count / n) for expert, count in ranked]


def layer_summary(layer: dict, eps: float, width_stat: str, filter_unmet: bool) -> dict:
    """Faithful paths, width stats, utility, and the consensus set for one layer."""
    selected = []
    for index, prompt in enumerate(layer["prompts"]):
        choice = select_set(prompt["sets"], eps)
        choice["prompt_idx"] = index
        selected.append(choice)
    n_prompts = len(selected)
    n_met = sum(row["met_eps"] for row in selected)
    scored = [row for row in selected if row["met_eps"]] if filter_unmet else selected
    if scored:
        widths = [row["n"] for row in scored]
        median_width = _median_width(widths)
        mode_width = _mode_width(widths)
        mean_width = sum(widths) / len(widths)
        distribution = {str(width): count for width, count in sorted(Counter(widths).items())}
        m_l = median_width if width_stat == "median" else mode_width
    else:
        median_width = None
        mode_width = None
        mean_width = None
        distribution = {}
        m_l = 0
    ranking = _utility(scored)
    consensus = ranking[:m_l]
    return {
        "layer": int(layer["layer"]),
        "n_prompts": n_prompts,
        "frac_meeting_eps": round(n_met / n_prompts, 6) if n_prompts else None,
        "m_l": m_l,
        "mean_width": None if mean_width is None else round(mean_width, 6),
        "median_width": median_width,
        "mode_width": mode_width,
        "width_distribution": distribution,
        "consensus_set": [expert for expert, _utility_score in consensus],
        "consensus_utility_scores": [
            {"expert": expert, "utility": round(score, 6)} for expert, score in consensus
        ],
        "top_experts": [
            {"expert": expert, "utility": round(score, 6)} for expert, score in ranking[:15]
        ],
        "per_prompt": [
            {
                "prompt_idx": row["prompt_idx"],
                "n": row["n"],
                "residual": row["residual"],
                "met_eps": row["met_eps"],
                "experts": row["experts"],
            }
            for row in selected
        ],
    }


def prompt_keys(path_doc: dict, n_prompts: int) -> list[dict]:
    """One label per path row, in file order.

    The map key is word when the row has one. A colon path has no word, so
    the key is the prompt string. A repeated key would hide a token.
    """
    rows = path_doc.get("per_prompt")
    found = len(rows) if isinstance(rows, list) else None
    if found != n_prompts:
        raise SystemExit(f"path JSON has {found} prompts, greedy file has {n_prompts}")
    labels = []
    seen = set()
    for row in rows:
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or prompt == "":
            raise SystemExit("a path row has no prompt")
        word = row.get("word")
        key = word if isinstance(word, str) and word != "" else prompt
        if key in seen:
            raise SystemExit(f"{key!r} is listed more than once")
        seen.add(key)
        label = {"key": key, "prompt": prompt}
        group = row.get("group")
        if isinstance(group, str) and group != "":
            label["group"] = group
        labels.append(label)
    return labels


def paths_by_prompt(layers: list[dict], labels: list[dict], eps: float) -> dict:
    """word -> that token's epsilon prefix at every MoE layer, layer 0 first."""
    n_prompts = len(labels)
    columns = [[] for _ in range(n_prompts)]
    for layer in sorted(layers, key=lambda row: int(row["layer"])):
        prompts = layer["prompts"]
        if len(prompts) != n_prompts:
            raise SystemExit(
                f"layer {layer['layer']} has {len(prompts)} prompts, path JSON has {n_prompts}"
            )
        for index, prompt in enumerate(prompts):
            columns[index].append(select_set(prompt["sets"], eps)["experts"])
    found = {}
    for label, expert_path in zip(labels, columns):
        entry = {"prompt": label["prompt"], "expert_path": expert_path}
        if "group" in label:
            entry["group"] = label["group"]
        found[label["key"]] = entry
    return found


def build_document(
    source: dict,
    eps: float,
    width_stat: str,
    filter_unmet: bool,
    path_doc: dict | None = None,
) -> dict:
    """One summary per layer, plus the epsilon this file was cut at.

    path_doc adds paths_by_prompt. The layer summary is unchanged.
    """
    document = {
        "model_id": source.get("model_id"),
        "run_id": source.get("run_id"),
        "epsilon": eps,
        "width_stat": width_stat,
        "filter_unmet": filter_unmet,
    }
    if path_doc is not None:
        if not source["layers"]:
            raise SystemExit("greedy file has no layers")
        n_prompts = len(source["layers"][0]["prompts"])
        labels = prompt_keys(path_doc, n_prompts)
        document["paths_by_prompt"] = paths_by_prompt(source["layers"], labels, eps)
    document["layers"] = [
        layer_summary(layer, eps, width_stat, filter_unmet) for layer in source["layers"]
    ]
    return document


def load_path_document(source: dict, paths_arg: str | None) -> dict:
    """The path JSON named by --paths, or the one the greedy file recorded."""
    recorded = paths_arg or source.get("paths")
    if not isinstance(recorded, str) or recorded == "":
        raise SystemExit(
            "--by-prompt needs --paths, or a greedy file that records its path JSON"
        )
    file = Path(recorded)
    if not file.is_file():
        raise SystemExit(f"path JSON not found: {recorded}")
    return json.loads(file.read_text())


def print_summary(document: dict) -> None:
    """layer, fraction meeting epsilon, consensus width, and the top three utilities."""
    print(f"{'layer':>5}  {'frac_met':>8}  {'m_l':>4}  top_3")
    for layer in document["layers"]:
        top = "  ".join(
            f"{row['expert']} ({row['utility']:.2f})" for row in layer["top_experts"][:3]
        )
        frac = layer["frac_meeting_eps"]
        frac_text = "  n/a" if frac is None else f"{frac:.2f}"
        print(f"{layer['layer']:>5}  {frac_text:>8}  {layer['m_l']:>4}  {top}")
    mapped = document.get("paths_by_prompt")
    if mapped is not None:
        print(f"{len(mapped)} paths_by_prompt")


def self_check() -> None:
    """One layer, three prompts. Two meet 0.2 at width 1 and 2. One never does."""
    source = {
        "model_id": "toy",
        "run_id": "0",
        "layers": [{
            "layer": 0,
            "prompts": [
                {"sets": [
                    {"n": 1, "experts": [4], "residual_error": 0.50},
                    {"n": 2, "experts": [4, 9], "residual_error": 0.10},
                ]},
                {"sets": [
                    {"n": 1, "experts": [4], "residual_error": 0.15},
                    {"n": 2, "experts": [4, 1], "residual_error": 0.00},
                ]},
                {"sets": [
                    {"n": 1, "experts": [7], "residual_error": 0.80},
                    {"n": 2, "experts": [7, 3], "residual_error": 0.40},
                ]},
            ],
        }],
    }
    full = build_document(source, 0.2, "median", False)
    layer = full["layers"][0]
    if layer["per_prompt"][0]["experts"] != [4, 9] or not layer["per_prompt"][0]["met_eps"]:
        raise SystemExit(f"prompt 0 {layer['per_prompt'][0]}")
    if layer["per_prompt"][2]["met_eps"] or layer["per_prompt"][2]["n"] != 2:
        raise SystemExit(f"unmet prompt {layer['per_prompt'][2]}")
    # Widths 2, 1, 2. Median is 2. Utility: 4 is in both met sets and the unmet set.
    if layer["median_width"] != 2 or layer["m_l"] != 2:
        raise SystemExit(f"width {layer['median_width']} m_l {layer['m_l']}")
    if layer["consensus_set"][0] != 4:
        raise SystemExit(f"consensus {layer['consensus_set']}")
    filtered = build_document(source, 0.2, "mode", True)["layers"][0]
    # Met widths are 2 and 1. Mode tie keeps the smaller width.
    if filtered["mode_width"] != 1 or filtered["m_l"] != 1:
        raise SystemExit(f"filtered mode {filtered['mode_width']} m_l {filtered['m_l']}")
    if filtered["consensus_set"] != [4]:
        raise SystemExit(f"filtered consensus {filtered['consensus_set']}")
    if abs(filtered["top_experts"][0]["utility"] - 1.0) > 1e-9:
        raise SystemExit(f"filtered utility {filtered['top_experts']}")
    if "paths_by_prompt" in full:
        raise SystemExit("paths_by_prompt was written without a path file")

    # Two tokens, layers stored out of order. cargo is keyed by word.
    # The second row has no word, so the key is the prompt.
    by_source = {
        "model_id": "toy",
        "layers": [
            {"layer": 1, "prompts": [
                {"sets": [{"n": 1, "experts": [2], "residual_error": 0.05}]},
                {"sets": [
                    {"n": 1, "experts": [8], "residual_error": 0.90},
                    {"n": 2, "experts": [8, 1], "residual_error": 0.30},
                ]},
            ]},
            {"layer": 0, "prompts": [
                {"sets": [
                    {"n": 1, "experts": [4], "residual_error": 0.50},
                    {"n": 2, "experts": [4, 9], "residual_error": 0.10},
                ]},
                {"sets": [
                    {"n": 1, "experts": [7], "residual_error": 0.80},
                    {"n": 2, "experts": [7, 3], "residual_error": 0.40},
                ]},
            ]},
        ],
    }
    path_doc = {"per_prompt": [
        {"prompt": "cargo", "word": "cargo", "group": "baselines"},
        {"prompt": "07:"},
    ]}
    mapped = build_document(by_source, 0.2, "median", False, path_doc)["paths_by_prompt"]
    cargo = mapped["cargo"]
    if cargo["prompt"] != "cargo" or cargo["group"] != "baselines":
        raise SystemExit(f"cargo label {cargo}")
    if cargo["expert_path"] != [[4, 9], [2]]:
        raise SystemExit(f"cargo path {cargo['expert_path']}")
    hour = mapped["07:"]
    if "group" in hour or hour["expert_path"] != [[7, 3], [8, 1]]:
        raise SystemExit(f"prompt key {hour}")
    try:
        prompt_keys({"per_prompt": [
            {"prompt": "cargo", "word": "cargo"},
            {"prompt": "other", "word": "cargo"},
        ]}, 2)
    except SystemExit:
        pass
    else:
        raise SystemExit("a repeated word was kept")
    try:
        prompt_keys({"per_prompt": [{"prompt": "only"}]}, 2)
    except SystemExit:
        pass
    else:
        raise SystemExit("a prompt-count mismatch was accepted")
    print("self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Faithful paths, expert utility, and a consensus set from greedy residual sets.",
    )
    parser.add_argument("--greedy-json", help="greedy_residual_sets JSON")
    parser.add_argument("--eps", type=float, default=0.2, help="relative L2 residual threshold")
    parser.add_argument("--width-stat", choices=("median", "mode"), default="median")
    parser.add_argument(
        "--filter-unmet",
        action="store_true",
        help="utility and m_l use only prompts whose residual reached eps",
    )
    parser.add_argument(
        "--by-prompt",
        action="store_true",
        help="add paths_by_prompt, one epsilon path per word, from the path JSON",
    )
    parser.add_argument(
        "--paths",
        help="path JSON for --by-prompt. Defaults to the path recorded in the greedy file",
    )
    parser.add_argument("--out", help="JSON path for the summary")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not args.greedy_json or not args.out:
        raise SystemExit("pass --greedy-json and --out")
    source = json.loads(Path(args.greedy_json).read_text())
    path_doc = load_path_document(source, args.paths) if args.by_prompt else None
    document = build_document(
        source, args.eps, args.width_stat, args.filter_unmet, path_doc,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1) + "\n")
    print_summary(document)
    print(out)


if __name__ == "__main__":
    main()
