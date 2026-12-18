import argparse
import ast
import json
import re
from pathlib import Path
from typing import Callable, Optional

import torch
from transformers import AutoTokenizer

from MoE_control.path_builder import build_expert_mask
from MoE_control.controller import PathController
from MoE_control.loading import load_causal_lm
from MoE_control.registry import MODEL_REGISTRY, get_model_spec

# Next-token lists in the log and in the rankings JSON. This is the vocabulary
# top-5, not the MoE router's top-k.
TOKEN_TOP_K = 5


MaskFn = Callable[[torch.Tensor, int], Optional[torch.Tensor]] # [input_ids, run_idx] returns a mask Tensor

def last_token_expert_mask(input_ids, tokenizer, spec, target_token, expert_path, device):
    """Mask expert_path on the final token only.

    build_expert_mask marks every occurrence of target_token. The ablation
    runs clear every earlier position, so only the last token is intervened
    on and any earlier colon stays dynamic. get_top_paths uses this same
    function so its ablated expert list is the route behind those logs.
    """
    mask = build_expert_mask(
        input_ids=input_ids,
        tokenizer=tokenizer,
        num_layers=len(spec["moe_layer_indices"]),
        num_experts=spec["num_experts"],
        token_rules={target_token: expert_path},
    )
    seq_len = input_ids.shape[1]
    tok_dim = [d for d, s in enumerate(mask.shape) if s == seq_len][0]
    mask.narrow(tok_dim, 0, seq_len - 1).zero_()
    return mask.to(device)

def run_experiment(
        model,
        tokenizer,
        model_id: str,
        prompts: list[str],
        conditions: dict[str, MaskFn],
        mode: str = "ablate",
        bias_strength: float = 4.0,
        n_runs: int = 1,
        generate: bool = False,
        on_forward: Optional[Callable[[dict], None]] = None,
        after_attach: Optional[Callable[[], None]] = None,
        output_hidden_states: bool = False,
        **generate_kwargs,
) -> dict[str, list[dict]]:
    """Run Experiment based on Condition.

    on_forward, when set, is called with the result record after each
    non-generation forward. get_top_paths uses it to copy expert-output
    norms before the next prompt overwrites the hook buffers. Generation
    runs the model many times per prompt, so the callback is not used there.

    after_attach runs immediately after the router hooks are registered.
    get_top_paths uses it to attach ExpertNormRecorder second, so that
    recorder's gate hook sees the logits the MoE block actually routes on,
    including experts set to -1e9.

    output_hidden_states puts the decoder outputs on the record for that
    callback. They are dropped after the callback so the kept results do
    not retain every layer of every prompt.
    """

    # Initialize PathController attached to model_id and intialize
    steer = PathController(model, mode=mode, bias_strength=bias_strength)
    steer.attach(model_id) # tag model id
    # Recorder must be registered after this hook. Forward hooks run in
    # registration order, and each sees the output the previous hook returned.
    if after_attach is not None:
        after_attach()

    # conditions is a
    results = {name: [] for name in conditions}

    # Run experiment
    try:
        with torch.no_grad():
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                seq_len = inputs["input_ids"].shape[1]

                for cond_type, mask_fn in conditions.items():
                    for run_idx in range(n_runs):
                        steer.trajectory.clear()
                        steer.set_mask(mask_fn(inputs["input_ids"].cpu(), run_idx))

                        if generate:
                            # generate off of text trajectory
                            out_ids = model.generate(**inputs, **generate_kwargs)
                            results[cond_type].append({
                                "text": tokenizer.decode(out_ids[0], skip_special_tokens=True),
                                "trajectory": dict(steer.trajectory),
                            })
                        else:

                            forward_kwargs = {"use_cache": False}
                            if output_hidden_states:
                                forward_kwargs["output_hidden_states"] = True
                            out = model(**inputs, **forward_kwargs)
                            record = {
                                "next_token_logits": out.logits[0,-1].detach().cpu(),
                                "trajectory": dict(steer.trajectory),
                            }
                            # Decoder outputs, including the embedding at index 0.
                            # The callback slices the position it needs. Dropped
                            # below so this list does not keep the whole sequence.
                            if output_hidden_states:
                                record["hidden_states"] = out.hidden_states
                            results[cond_type].append(record)
                            # Snapshot side-channel hooks (expert norms) while this
                            # forward's buffers are still the ones just written.
                            if on_forward is not None:
                                on_forward(record)
                            record.pop("hidden_states", None)

    finally:
        steer.detach()
    return results


def kl_baseline_to_ablated(base_logits, ablate_logits):
    """KL(baseline || ablated), in nats.

    Weights the change by the tokens the untouched model was about to emit.
    Zero when the two next-token distributions match.
    """
    log_p = torch.log_softmax(base_logits.float(), dim=-1)
    log_q = torch.log_softmax(ablate_logits.float(), dim=-1)
    return float((log_p.exp() * (log_p - log_q)).sum())


def _printed_kl(kl: float) -> float:
    """The four-decimal KL the log line shows, so the JSON matches the print."""
    return float(f"{kl:.4f}")


def vocab_ranks(logits: torch.Tensor) -> torch.Tensor:
    """1-based rank of every vocabulary id. Rank 1 is the highest logit."""
    order = torch.argsort(logits.float(), descending=True, stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(1, order.numel() + 1)
    return rank


def _top_entries(logits, tokenizer, k):
    """Top-k decoded tokens, their ids, and the full softmax."""
    probs = torch.softmax(logits.float(), dim=-1)
    values, indices = probs.topk(k)
    entries = []
    for value, index in zip(values.tolist(), indices.tolist()):
        entries.append({
            "token_id": int(index),
            "token": tokenizer.decode([int(index)]),
            "prob": round(float(value), 3),
        })
    return probs, entries


def _rank_row(token, baseline_rank, ablated_rank, baseline_prob, ablated_prob):
    """One token's move from the baseline distribution to the ablated one.

    delta is ablated rank minus baseline rank. Positive means the token fell.
    A rank or probability is None when this record was rebuilt from a log that
    only kept the top 5, and the token was not in that other list.
    """
    if baseline_rank is None or ablated_rank is None:
        delta = None
    else:
        delta = ablated_rank - baseline_rank
    return {
        "token": token,
        "baseline_rank": baseline_rank,
        "ablated_rank": ablated_rank,
        "delta": delta,
        "baseline_prob": baseline_prob,
        "ablated_prob": ablated_prob,
    }


def ranking_from_logits(base_logits, ablate_logits, tokenizer, k=TOKEN_TOP_K):
    """Top-k lists, KL, and the rank change of each of those tokens.

    Ranks are looked up in the full vocabulary, so a token that leaves the
    other top-k still has a real rank on that side.
    """
    base_probs, base_top = _top_entries(base_logits, tokenizer, k)
    abl_probs, abl_top = _top_entries(ablate_logits, tokenizer, k)
    base_rank = vocab_ranks(base_logits)
    abl_rank = vocab_ranks(ablate_logits)

    def rows(entries):
        out = []
        for entry in entries:
            tid = entry["token_id"]
            out.append(_rank_row(
                entry["token"],
                int(base_rank[tid]),
                int(abl_rank[tid]),
                round(float(base_probs[tid]), 3),
                round(float(abl_probs[tid]), 3),
            ))
        return out

    return {
        "baseline": [[entry["token"], entry["prob"]] for entry in base_top],
        "ablated": [[entry["token"], entry["prob"]] for entry in abl_top],
        "kl": _printed_kl(kl_baseline_to_ablated(base_logits, ablate_logits)),
        "rank_change": {
            "baseline_top5": rows(base_top),
            "ablated_top5": rows(abl_top),
        },
    }


def _find_in_top(pairs, token):
    """1-based rank and probability of token inside a logged top-5, or (None, None)."""
    for index, (logged, prob) in enumerate(pairs):
        if logged == token:
            return index + 1, prob
    return None, None


def ranking_from_logged_top5(baseline, ablated, kl):
    """Same record as ranking_from_logits, using only the five pairs a log kept.

    A token missing from the other list has a null rank and a null delta.
    The full vocabulary was not saved, so the rank cannot be recovered.
    """
    def rows(own, other, own_is_baseline):
        out = []
        for index, (token, prob) in enumerate(own):
            other_rank, other_prob = _find_in_top(other, token)
            if own_is_baseline:
                baseline_rank, baseline_prob = index + 1, prob
                ablated_rank, ablated_prob = other_rank, other_prob
            else:
                ablated_rank, ablated_prob = index + 1, prob
                baseline_rank, baseline_prob = other_rank, other_prob
            out.append(_rank_row(
                token, baseline_rank, ablated_rank, baseline_prob, ablated_prob,
            ))
        return out

    return {
        "baseline": [[token, prob] for token, prob in baseline],
        "ablated": [[token, prob] for token, prob in ablated],
        "kl": kl,
        "rank_change": {
            "baseline_top5": rows(baseline, ablated, True),
            "ablated_top5": rows(ablated, baseline, False),
        },
    }


def collect_rankings(tokenizer, prompts, baseline_records, ablate_records):
    """One rankings record per prompt, plus the unrounded KL values for the mean."""
    if len(prompts) != len(baseline_records) or len(prompts) != len(ablate_records):
        raise RuntimeError(
            f"{len(prompts)} prompts, {len(baseline_records)} baseline forwards, "
            f"{len(ablate_records)} ablated forwards"
        )
    rows = []
    raw_kls = []
    for prompt, base, ablated in zip(prompts, baseline_records, ablate_records):
        raw = kl_baseline_to_ablated(base["next_token_logits"], ablated["next_token_logits"])
        raw_kls.append(raw)
        record = ranking_from_logits(
            base["next_token_logits"], ablated["next_token_logits"], tokenizer,
        )
        # ranking_from_logits already rounded KL. Keep that value: it is the
        # one print_ranking writes, so the file and the log agree.
        rows.append({"prompt": prompt, **record})
    return rows, raw_kls


def format_rank_move(row):
    """'30' 1->2 (+1), or '45' 3->>5 when the other rank was not in the log."""
    token = repr(row["token"])
    baseline_rank = row["baseline_rank"]
    ablated_rank = row["ablated_rank"]
    if baseline_rank is None:
        return f"{token} >5->{ablated_rank}"
    if ablated_rank is None:
        return f"{token} {baseline_rank}->>5"
    delta = row["delta"]
    if delta > 0:
        signed = f"(+{delta})"
    elif delta < 0:
        signed = f"({delta})"
    else:
        signed = "(0)"
    return f"{token} {baseline_rank}->{ablated_rank} {signed}"


def print_ranking(record):
    """The log block, plus where each top-5 token moved.

    The first four lines stay in the form plot_jaccard_kl.parse_kl reads:
    a prompt repr, the baseline top-5, the ablated top-5, and `  kl <float>`.
    """
    # Tuples, so the printed list matches the older logs: [('30', 0.321), ...].
    baseline = [(token, prob) for token, prob in record["baseline"]]
    ablated = [(token, prob) for token, prob in record["ablated"]]
    print(repr(record["prompt"]))
    print("  baseline", baseline)
    print("  ablated ", ablated)
    print(f"  kl {record['kl']:.4f}")
    # "baseline" is one character longer than "ablated", so the token lists line up.
    print("  rank baseline  " + "  ".join(
        format_rank_move(row) for row in record["rank_change"]["baseline_top5"]
    ))
    print("  rank ablated   " + "  ".join(
        format_rank_move(row) for row in record["rank_change"]["ablated_top5"]
    ))


def print_mean_kl(raw_kls):
    if not raw_kls:
        return None
    mean = _printed_kl(sum(raw_kls) / len(raw_kls))
    print(f"mean kl {mean:.4f}  n={len(raw_kls)}")
    return mean


def rankings_document(model_id, name, run_id, prompts, mean_kl):
    """Rankings JSON. prompts already include baseline, ablated, kl, and rank_change."""
    return {
        "model_id": model_id,
        "name": name,
        "run_id": run_id,
        "n_prompts": len(prompts),
        "mean_kl": mean_kl,
        "top_k": TOKEN_TOP_K,
        "prompts": prompts,
    }


def results_base(config_path: str) -> Path:
    """results/<model>/<category> for a config at configs/<model>/<category>/<file>.json.

    Same folder rule as get_top_paths.output_dirs. A config sitting directly
    in configs/ uses results/misc/.
    """
    path = Path(config_path)
    category = path.parent.name
    model = path.parent.parent.name
    if category == "configs":
        return Path("results") / "misc"
    if model == "configs":
        raise ValueError(
            f"{config_path} is missing a model folder. "
            "Use configs/<model>/<category>/<file>.json, for example configs/olmoe/colon/foo.json."
        )
    return Path("results") / model / category


def rankings_out_path(config_path: str, name: str, run_id: Optional[str]) -> Path:
    """results/<model>/<category>/rankings/rankings_<name>[_<run_id>].json."""
    stem = f"rankings_{name}_{run_id}" if run_id else f"rankings_{name}"
    return results_base(config_path) / "rankings" / f"{stem}.json"


def write_rankings(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1) + "\n")
    print(f"rankings -> {path}")


def model_id_for_slug(slug: str) -> Optional[str]:
    """The Hugging Face id for a results/logs folder, when only one checkpoint uses it.

    qwen3_30b is shared by the bf16 and FP8 checkpoints, so that slug has no
    single id. The caller stores null in that case.
    """
    hits = [model_id for model_id, spec in MODEL_REGISTRY.items() if spec["slug"] == slug]
    if len(hits) == 1:
        return hits[0]
    return None


def parse_rankings_log(path: Path) -> tuple[list[dict], Optional[float], Optional[int]]:
    """Prompt records from a run_experiment log, plus the printed mean and n.

    Prompt lines are repr(prompt). Baseline and ablated lines are Python
    lists of (token, probability). Lines that are not that block are ignored,
    including the rank lines this script now prints.
    """
    src = Path(path)
    if not src.exists():
        raise SystemExit(f"missing {src}")
    text = src.read_text()
    pending = None
    baseline = None
    ablated = None
    records = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if line.startswith("'") or line.startswith('"'):
            try:
                pending = ast.literal_eval(line)
            except (SyntaxError, ValueError) as exc:
                raise SystemExit(f"{src}:{line_no} is not a prompt repr: {exc}") from exc
            baseline = None
            ablated = None
            continue
        body = line.strip()
        if pending is None:
            continue
        if body.startswith("baseline "):
            baseline = ast.literal_eval(body[len("baseline "):])
        elif body.startswith("ablated "):
            ablated = ast.literal_eval(body[len("ablated "):])
        elif body.startswith("kl ") and baseline is not None and ablated is not None:
            kl = float(body.split()[-1])
            record = ranking_from_logged_top5(baseline, ablated, kl)
            records.append({"prompt": pending, **record})
            pending = None
            baseline = None
            ablated = None
    if not records:
        raise SystemExit(f"{src} has no baseline / ablated / kl blocks")
    mean_kl = None
    n_logged = None
    match = re.search(r"^mean kl\s+([0-9.eE+-]+)\s+n=(\d+)\s*$", text, re.M)
    if match:
        mean_kl = float(match.group(1))
        n_logged = int(match.group(2))
        if n_logged != len(records):
            raise SystemExit(
                f"{src} says n={n_logged} but {len(records)} prompt blocks were parsed"
            )
    return records, mean_kl, n_logged


def rankings_path_for_log(log_path: Path) -> Path:
    """results/<model>/<category>/rankings/rankings_<log stem>.json.

    The log stem's dots become underscores, so
    ablate_time90_on_time_diverse.8879824.out lands at
    rankings_ablate_time90_on_time_diverse_8879824.json.
    """
    category = log_path.parent.name
    model = log_path.parent.parent.name
    stem = log_path.stem.replace(".", "_")
    return Path("results") / model / category / "rankings" / f"rankings_{stem}.json"


def _name_and_run_id(stem: str) -> tuple[str, Optional[str]]:
    """Split a trailing _<job id> off a rankings stem. The rest is the name."""
    name, sep, run_id = stem.rpartition("_")
    if sep and run_id.isdigit():
        return name, run_id
    return stem, None


def write_rankings_from_log(log_path: str, out: Optional[str] = None) -> Path:
    """Turn one existing log into a rankings JSON. Does not load the model."""
    src = Path(log_path)
    records, mean_kl, _n = parse_rankings_log(src)
    if mean_kl is None:
        mean_kl = _printed_kl(sum(row["kl"] for row in records) / len(records))
    dest = Path(out) if out else rankings_path_for_log(src)
    stem = dest.stem
    if stem.startswith("rankings_"):
        stem = stem[len("rankings_"):]
    name, run_id = _name_and_run_id(stem)
    # logs/<model>/<category>/... — the model folder is the registry slug.
    document = rankings_document(
        model_id_for_slug(src.parent.parent.name),
        name,
        run_id,
        records,
        mean_kl,
    )
    write_rankings(dest, document)
    return dest


def run_config(config_path, cfg, model, tokenizer, spec, run_id, out=None):
    """Baseline and ablated forward for one config, then its rankings JSON."""
    print(f"=== config {config_path} ===")

    if "factorial" in cfg or "colon_paths" in cfg:
        # Both colon designs share a clean reference for all masks on a prompt.
        from scripts.trials.colon_factorial import run_factorial, run_heldout

        trial = run_factorial if "factorial" in cfg else run_heldout
        document = trial(cfg, model, tokenizer, spec, run_id)
        dest = Path(out) if out else rankings_out_path(config_path, cfg["name"], run_id)
        write_rankings(dest, document)
        return

    def ablate_mask(input_ids, run_idx):
        # Same last-token mask get_top_paths records, so the KL logs and the
        # ablated expert paths describe one intervention.
        return last_token_expert_mask(
            input_ids,
            tokenizer,
            spec,
            cfg["target_token"],
            cfg["expert_path"],
            model.device,
        )

    results = run_experiment(
        model,
        tokenizer,
        cfg["model_id"],
        prompts=cfg["prompts"],
        conditions={
            "baseline": lambda input_ids, run_idx: None,
            "ablate": ablate_mask,
        },
        mode=cfg["mode"],
        generate=False,
    )

    rows, raw_kls = collect_rankings(
        tokenizer, cfg["prompts"], results["baseline"], results["ablate"],
    )
    for record in rows:
        print_ranking(record)
    mean_kl = print_mean_kl(raw_kls)
    name = cfg.get("name", Path(config_path).stem)
    document = rankings_document(cfg["model_id"], name, run_id, rows, mean_kl)
    out = Path(out) if out else rankings_out_path(config_path, name, run_id)
    write_rankings(out, document)


def main():
    parser = argparse.ArgumentParser()
    # Several configs share one model load. Each writes its own rankings file.
    parser.add_argument("--config", nargs="+", default=["configs/olmoe/ablate/ablate_top1_on_type.json"])
    # Appended to the rankings filename so a second cluster job does not overwrite the first.
    parser.add_argument("--run-id", default=None)
    # Rebuild a rankings JSON from a log that only printed the top 5. No model load.
    parser.add_argument("--from-log", default=None)
    parser.add_argument("--out", default=None, help="Rankings JSON path. Default follows the config or the log.")
    args = parser.parse_args()

    if args.from_log:
        write_rankings_from_log(args.from_log, args.out)
        return

    configs = []
    for path in args.config:
        with open(path) as f:
            configs.append((path, json.load(f)))
    model_ids = sorted({cfg["model_id"] for _, cfg in configs})
    if len(model_ids) > 1:
        raise SystemExit(f"--config files name more than one model_id: {', '.join(model_ids)}")
    if args.out and len(configs) > 1:
        raise SystemExit("--out names one file; pass a single --config with it")

    model_id = model_ids[0]
    spec = get_model_spec(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, clean_up_tokenization_spaces=False)
    model = load_causal_lm(model_id)

    for path, cfg in configs:
        run_config(path, cfg, model, tokenizer, spec, args.run_id, args.out)


if __name__ == "__main__":
    main()
