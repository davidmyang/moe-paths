"""Summarize stored colon experiments without a checkpoint or a new forward."""
import csv
import json
from pathlib import Path

import numpy as np

from MoE_control.registry import get_model_spec
from scripts.analysis.archive import read
from scripts.analysis.groups import type_group_keys

OUT = Path("figs/colon/rq1")
QWEN = Path("configs/qwen3_30b")


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def local_and_fixed():
    """Keep local clean-weight errors separate from rerouted next-token scores."""
    curve, fixed, consensus = [], [], []
    for slug, job in [("qwen3_30b", "9193337"), ("olmoe", "9189931"), ("deepseek_moe_16b", "9228702")]:
        base = Path("data") / slug / "colon"
        cfgs = Path("configs") / slug / "colon"
        greedy = read(base / "sets" / f"greedy_type_annotation_{job}.json.gz")
        spec = get_model_spec(greedy["model_id"])
        layers, k = len(spec["moe_layer_indices"]), spec["top_k"]
        err = np.array([[[s["residual_error"] for s in p["sets"]] for p in layer["prompts"]]
                        for layer in greedy["layers"]])
        n = len(read(cfgs / "type_annotation_test.json")["prompts"])
        assert err.shape == (layers, n, k) and np.isfinite(err).all()
        assert np.all(np.diff(err, axis=2) <= 0)
        for m, errors in enumerate(err.transpose(2, 0, 1), 1):
            ok = errors <= 0.2
            curve.append(dict(model=slug, job=job, m=m, k=k, mean_error=errors.mean(),
                              pairs_met=ok.sum(), pairs=ok.size, fraction_met=ok.mean(),
                              prompts_all_layers=ok.all(axis=0).sum(), prompts=n))

        # Check that the fixed intervention uses the utility-ranked consensus.
        paths = {}
        for f in sorted((base / "sets").glob(f"utility_type_annotation_{job}*.json.gz")):
            u = read(f)
            assert u["model_id"] == greedy["model_id"]
            paths[u["epsilon"]] = [l["consensus_set"] for l in u["layers"]]
            for layer, decoder in zip(u["layers"], spec["moe_layer_indices"], strict=True):
                consensus.append(dict(model=slug, job=job, epsilon=u["epsilon"], decoder_layer=decoder,
                                      mean_prompt_width=layer["mean_width"], m=layer["m_l"],
                                      expert_ids=json.dumps(layer["consensus_set"])))
        configs = {read(f).get("name"): f for f in cfgs.glob("*.json")}
        rankings = list((base / "rankings").glob("rankings_*.json.gz"))
        rankings.extend((base.parent / "ablate/rankings").glob("rankings_ablate_top*_on_type_*.json.gz"))
        for f in sorted(rankings):
            d = read(f)
            cfg_path = (cfgs.parent / "ablate" / (d["name"] + ".json")
                        if f.parent.parent.name == "ablate" else configs[d["name"]])
            cfg = read(cfg_path)
            rows, path = d["prompts"], cfg["expert_path"]
            assert d["model_id"] == cfg["model_id"] == greedy["model_id"]
            assert [r["prompt"] for r in rows] == cfg["prompts"]
            assert len(rows) == d["n_prompts"] and len(path) == layers
            eps = next((e for e, p in paths.items() if p == path), "")
            if "rand" in d["name"]:
                assert any(list(map(len, p)) == list(map(len, path)) for p in paths.values())
            elif "top1" in d["name"] or "topsaliency" in d["name"]:
                assert all(len(ids) == 1 for ids in path)
            else:
                assert eps != "", f
            agree = [r["baseline"][0][0] == r["ablated"][0][0] for r in rows]
            assert abs(np.mean([r["kl"] for r in rows]) - d["mean_kl"]) < 0.00011
            fixed.append(dict(model=slug, name=d["name"], job=d["run_id"], mode=cfg["mode"],
                              epsilon=eps, mean_width=np.mean(list(map(len, path))), k=k,
                              n=len(rows), unique=len(set(cfg["prompts"])), mean_kl=d["mean_kl"],
                              retained=sum(agree), retention=np.mean(agree), source=f))
    save("local_width.csv", curve)
    save("fixed_paths.csv", fixed)
    save("consensus.csv", consensus)
    return curve


def groups(prompts):
    # Join related functions/arguments across the entire source before subsetting.
    labels = {}
    for p in prompts:
        keys = type_group_keys(p)
        ids = {labels.get(key, key) for key in keys}
        leader = min(ids)
        labels.update({key: leader for key, label in labels.items() if label in ids})
        labels.update(dict.fromkeys(keys, leader))
    return {p: labels[type_group_keys(p)[0]] for p in prompts}


def factorial():
    source = read(QWEN / "colon/type_annotation_test.json")
    spec = get_model_spec(source["model_id"])
    layer_ids = list(spec["moe_layer_indices"])
    n, k = len(layer_ids), spec["top_k"]
    labels = groups(source["prompts"])
    configs = sorted((QWEN / "ablate").glob("ablate_type_factorial_*.json"))
    assert sorted(p for f in configs for p in read(f)["prompts"]) == sorted(labels)
    plan = read(configs[0])["factorial"]
    spans = plan["spans"]
    regions = [r for r in "EML" for _ in range(n // 3)]
    original = [f"{m}_{s}" for m in plan["methods"] for s in spans]
    batches = {"pilot": [], "remaining": []}
    paired = []
    for cfg_path in configs:
        cfg = read(cfg_path)
        files = list(Path("data/qwen3_30b/ablate/rankings").glob(f"rankings_{cfg['name']}_*.json.gz"))
        # Refuse duplicate retries rather than silently double-count a shard.
        if len(files) != 1:
            raise ValueError(f"Select one complete run for {cfg['name']}: {files}")
        d = read(files[0])
        assert d["model_id"] == cfg["model_id"] == source["model_id"]
        assert d["factorial"] == cfg["factorial"] and d["name"] == cfg["name"]
        assert {k: v for k, v in d["factorial"].items() if k not in ("gate_control", "saliency_control")} == plan
        gate = d["factorial"].get("gate_control", False)
        saliency = d["factorial"].get("saliency_control", False)
        keys = original + (["GM_EML"] if gate else []) + (["SM_EML"] if saliency else [])
        assert d["layer_indices"] == layer_ids and d["regions"] == regions
        assert [p["prompt"] for p in d["prompts"]] == cfg["prompts"]
        assert len(d["prompts"]) == d["n_prompts"]
        batch = "pilot" if cfg_path == configs[0] else "remaining"
        for p in d["prompts"]:
            scores, paths = p["scores"], p["paths"]
            assert set(scores) == {"baseline", *keys} and scores["baseline"]["kl"] == 0
            for key in keys:
                s = scores[key]
                start = regions.index(key.split("_")[1][0])
                assert np.isfinite([s["kl"], s["types"]]).all()
                for metric in ("absolute_l2", "relative_l2"):
                    v = s[metric]
                    assert len(v) == n and np.isfinite(v).all() and not any(v[:start])
            fm, rm = paths["FM"], paths["RM"]
            assert len(fm) == len(rm) == n
            assert all(1 <= len(set(a)) == len(a) == len(b) == len(set(b)) <= k for a, b in zip(fm, rm))
            if gate:
                gm = paths["GM"]
                assert list(map(len, gm)) == list(map(len, fm))
                assert all(a >= b - 1e-6 for a, b in zip(p["clean_gate_mass"]["GM"], p["clean_gate_mass"]["FM"]))
            if saliency:
                sm = paths["SM"]
                assert list(map(len, sm)) == list(map(len, fm))
                assert all(len(set(a)) == len(a) and a[0] == b[0] for a, b in zip(sm, paths["S1"]))
            group = labels[p["prompt"]]
            batches[batch].append((group, p))
            paired.append(dict(batch=batch, job=d["run_id"], group=group, prompt=p["prompt"],
                               width=np.mean(list(map(len, fm))),
                               same_set=np.mean([set(a) == set(b) for a, b in zip(fm, rm)]),
                               GM_mass=np.mean(p["clean_gate_mass"]["GM"]) if gate else "",
                               GM_EML=scores["GM_EML"]["kl"] if gate else "",
                               SM_mass=np.mean(p["clean_gate_mass"]["SM"]) if saliency else "",
                               SM_EML=scores["SM_EML"]["kl"] if saliency else "",
                               **{m+"_mass": np.mean(p["clean_gate_mass"][m]) for m in ("FM", "RM")},
                               **{key: scores[key]["kl"] for key in original}))
    if not paired:
        raise FileNotFoundError("No factorial rankings available")
    save("paired_kl.csv", paired)
    means, contrasts = [], []
    for batch, rows in batches.items():
        if not rows:
            continue
        scores = [p["scores"] for _, p in rows]
        kl = {}
        for key in scores[0]:
            kl[key] = np.array([s[key]["kl"] for s in scores])
            means.append(dict(batch=batch, n=len(rows), condition=key, mean_kl=kl[key].mean(),
                              retained=sum(s[key].get("top1_retained", True) for s in scores),
                              type_mass=np.mean([s[key]["types"] for s in scores])))
        pairs = [(f"FM_{s}", f"RM_{s}") for s in spans] + [("F1_EML", m+"_EML") for m in ("R1","S1")]
        if "GM_EML" in kl:
            pairs.append(("FM_EML", "GM_EML"))
        if "SM_EML" in kl:
            pairs.append(("FM_EML", "SM_EML"))
        contrasts.extend(paired_intervals(batch, [g for g, _ in rows], kl, pairs))
    save("factorial.csv", means)
    save("contrasts.csv", contrasts)
    return contrasts


def bootstrap_groups(labels):
    # Sample connected groups with replacement. Each prompt has equal weight.
    ids, idx = np.unique(labels, return_inverse=True)
    draws = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids)))
    sizes = np.bincount(idx)[draws].sum(axis=1)

    def interval(values):
        boot = np.bincount(idx, weights=values)[draws].sum(axis=1) / sizes
        return np.quantile(boot, [.025, .975])

    return interval


def paired_intervals(batch, labels, kl, pairs):
    interval = bootstrap_groups(labels)
    for a, b in pairs:
        delta = kl[a] - kl[b]
        lo, hi = interval(delta)
        yield dict(batch=batch, a=a, b=b, n=len(labels), groups=len(set(labels)),
                   mean_delta=delta.mean(), lower95=lo, upper95=hi,
                   median_delta=np.median(delta), positive=(delta > 0).sum())


def heldout():
    """Pool only out-of-fold predictions, requiring every prompt exactly once."""
    configs = sorted((QWEN / "heldout").glob("rq1_type_fold*_part*.json"))
    source = read(QWEN / "colon/type_annotation_test.json")
    labels = groups(source["prompts"])
    rows, folds = [], []
    for f in configs:
        cfg = read(f)
        files = list(Path("data/qwen3_30b/heldout/rankings").glob(f"rankings_{f.stem}_*.json.gz"))
        if len(files) != 1:
            raise ValueError(f"Select one complete result for {f.stem}: {files}")
        d = read(files[0])
        assert d["model_id"] == source["model_id"] and d["fold"] == cfg["fold"]
        assert d["name"] == f.stem and d["colon_paths"] == cfg["colon_paths"]
        assert [p["prompt"] for p in d["prompts"]] == cfg["prompts"]
        for p in d["prompts"]:
            assert set(p["scores"]) == {"baseline", *cfg["colon_paths"]}
            assert p["scores"]["baseline"]["kl"] == 0
            rows.append(p)
            folds.append(d["fold"])
    if not rows:
        raise ValueError("Missing held-out configs")
    assert sorted(p["prompt"] for p in rows) == sorted(labels)
    assert not ({labels[p["prompt"]] for p, f in zip(rows, folds) if f == 0}
                & {labels[p["prompt"]] for p, f in zip(rows, folds) if f == 1})
    kl = {key: np.array([p["scores"][key]["kl"] for p in rows]) for key in rows[0]["scores"]}
    assert all(np.isfinite(v).all() for v in kl.values())
    means = []
    for key, values in kl.items():
        retained = sum(p["scores"][key].get("top1_retained", key == "baseline") for p in rows)
        means.append(dict(condition=key, n=len(rows), mean_kl=values.mean(), retained=retained,
                          retention=retained / len(rows)))
    pairs = [("keep_consensus", "keep_modal")]
    for mode in ("keep", "ablate"):
        # Average seeds within prompt, so replicates are never treated as new prompts.
        kl[f"{mode}_random"] = np.mean([kl[f"{mode}_random{s}"] for s in range(3)], axis=0)
        pairs.extend((f"{mode}_consensus", f"{mode}_{b}") for b in ("gate", "random"))
    save("heldout.csv", means)
    save("heldout_contrasts.csv", list(paired_intervals(
        "heldout", [labels[p["prompt"]] for p in rows], kl, pairs)))
    width_figure(rows, folds, labels, get_model_spec(source["model_id"])["top_k"])


def width_figure(rows, folds, labels, k):
    """Resample whole groups within each evaluation fold, keeping fitted paths fixed."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    weights = np.zeros((10000, len(rows)), dtype=np.int16)
    for fold in (0, 1):
        indices = np.flatnonzero(np.asarray(folds) == fold)
        groups, inverse = np.unique([labels[rows[i]["prompt"]] for i in indices], return_inverse=True)
        counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), 10000)
        weights[:, indices] = counts[:, inverse]
    widths = np.arange(1, k + 1)
    table = [dict(m=m) for m in widths]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for ax, key, title, cutoff in zip(axes, ("kl", "top1_retained"),
                                     ("A   Mean KL (nats, log scale)", "B   Top-1 agreement (%)"),
                                     (0.1, 0.9)):
        a = np.array([[p["scores"][f"keep_m{m}"][key] for m in widths] for p in rows], float)
        boot = (weights @ a) / weights.sum(axis=1, keepdims=True)
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        mean = a.mean(axis=0)
        for j, row in enumerate(table):
            row.update({key: mean[j], key+"_low": lo[j], key+"_high": hi[j]})
            for fold in (0, 1):
                row[f"{key}_fold{fold}"] = a[np.asarray(folds) == fold, j].mean()
        scale = 100 if key == "top1_retained" else 1
        if key == "kl":
            ax.set_yscale("log")
        ax.axhline(cutoff * scale, ls="--", color="#B34C16", lw=1.3)
        ax.errorbar(widths, mean * scale, yerr=np.array([mean-lo, hi-mean])*scale,
                    fmt="o-", color="#006D73", capsize=3, ms=4)
        ax.set(xticks=widths, xlabel="Experts allowed per layer")
        ax.set_title(title, loc="left", size=11, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    save("heldout_width.csv", table)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"heldout_width.{ext}", dpi=300)
    plt.close(fig)


def figure(curve, contrasts):
    """Separate local coverage and behavioral effects, with their own denominators."""
    import matplotlib.pyplot as plt

    local = [r for r in curve if r["model"] == "qwen3_30b"]
    for batch in sorted({c["batch"] for c in contrasts}):
        rows = {c["a"][3:]: c for c in contrasts if c["batch"] == batch and c["b"].startswith("RM_")}
        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        teal, orange = "#006D73", "#AF501B"
        x = [r["m"] for r in local]
        for field, label, color, marker in [("fraction_met", "Prompt–layer pairs", teal, "o"),
                                             ("prompts_all_layers", "Prompts passing every layer", orange, "s")]:
            y = [100 * r[field] / (1 if field == "fraction_met" else r["prompts"]) for r in local]
            left.plot(x, y, marker=marker, ms=5, color=color, label=label)
        left.set(xticks=x, xlabel="Greedy prefix width m", ylabel="Relative error ≤ 0.2 (%)", ylim=(-4, 105))
        left.legend(loc="upper left", frameon=False, fontsize=9)
        left.set_title(f"A   Local reconstruction ({local[0]['prompts']} prompts)", loc="left", size=11, weight="bold")
        right.axvline(0, color="#73828B", lw=1)
        for i, span in enumerate(rows):
            c = rows[span]
            color = teal if span == "EML" else "#546977"
            right.plot([c["lower95"], c["upper95"]], [i, i], color=color, lw=2)
            right.scatter(c["mean_delta"], i, s=32, color=color, zorder=3)
        right.set(yticks=range(len(rows)), yticklabels=list(rows), ylim=(len(rows)-0.5, -0.5),
                  xlabel="KL difference, selected − random (nats)")
        right.set_title(f"B   Paired ablation ({batch}, n = {rows['EML']['n']})", loc="left", size=11, weight="bold")
        for ax, axis in [(left, "y"), (right, "x")]:
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis=axis, color="#E0E6EA", lw=0.7)
            ax.tick_params(length=0, pad=5)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"qwen_colon_{batch}.{ext}", dpi=300)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    figure(local_and_fixed(), factorial())
    heldout()
    print(f"Wrote colon tables to {OUT}")


if __name__ == "__main__":
    main()
