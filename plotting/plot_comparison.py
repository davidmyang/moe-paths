"""Compare matched-width expert ablations on the same 450 non-pilot prompts."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from MoE_control.registry import get_model_spec
from plotting.plot_top1_shared import MODELS
from scripts.analysis.archive import read
from scripts.analysis.summarize_colon_rq1 import bootstrap_groups, groups

METHODS = {
    "SM": ("Saliency", "#3952A6"),
    "FM": ("Reconstruction", "#00796B"),
    "GM": ("Router", "#B94D1A"),
    "RM": ("Random", "#637989"),
}


def summarize(slug, labels, expected):
    rows = []
    for part in range(1, 10):
        name = f"ablate_type_factorial_{part:02}"
        cfg = read(Path(f"configs/{slug}/ablate/{name}.json"))
        src, = Path(f"data/{slug}/ablate/rankings").glob(f"rankings_{name}_*.json.gz")
        doc = read(src)
        spec = get_model_spec(doc["model_id"])
        if (doc["model_id"] != cfg["model_id"] or spec["slug"] != slug
                or doc["name"] != name or doc["factorial"] != cfg["factorial"]
                or doc["layer_indices"] != list(spec["moe_layer_indices"])
                or [p["prompt"] for p in doc["prompts"]] != cfg["prompts"]):
            raise ValueError(f"Shard mismatch in {src}")
        rows.extend(doc["prompts"])

    prompts = [p["prompt"] for p in rows]
    if len(prompts) != len(expected) or set(prompts) != expected:
        raise ValueError(f"Incorrect confirmation prompt set for {slug}")
    interval = bootstrap_groups([labels[p] for p in prompts])
    results = []
    for key in METHODS:
        # Overlap counts exact unordered sets at one prompt and one MoE layer.
        same = total = width = 0
        for p in rows:
            for ref, selected, _ in zip(p["paths"]["FM"], p["paths"][key],
                                        spec["moe_layer_indices"], strict=True):
                if not 1 <= len(ref) == len(selected) == len(set(selected)) <= spec["top_k"]:
                    raise ValueError(f"Unmatched width for {slug} {key}")
                same += set(ref) == set(selected)
                total += 1
                width += len(selected)
        scores = [p["scores"][f"{key}_EML"] for p in rows]
        kl = np.array([s["kl"] for s in scores])
        lo, hi = interval(kl)
        results.append(dict(method=key, n=len(rows), mean_width=width/total,
                            mean_kl=kl.mean(), lower95=lo, upper95=hi,
                            retained=sum(s["top1_retained"] for s in scores),
                            same_as_FM=same, pairs=total, agreement=same/total))
    return results


def plot(slug, title, rows):
    out = Path("figs") / slug / "ablate/confirmation_450"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "methods.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    fig.suptitle(f"{title}   /   Matched ablations on {rows[0]['n']} Python annotations",
                 fontsize=13, weight="bold", color="#162D42")
    limit = max(row["upper95"] for row in rows)
    for i, row in enumerate(rows):
        key = row["method"]
        _, color = METHODS[key]
        mean, lo, hi = row["mean_kl"], row["lower95"], row["upper95"]
        left.hlines(i, 0, mean, color=color, alpha=0.16, lw=6)
        left.hlines(i, lo, hi, color=color, lw=2)
        left.scatter(mean, i, color=color, edgecolor="white", zorder=3, s=48)
        left.text(hi + .035*limit, i, f"{mean:.3f}", va="center", color=color, weight="bold")
    left.set(xlim=(0, 1.3*limit), ylim=(len(rows)-.5, -.5), yticks=range(len(rows)),
             yticklabels=[f"{name}  {key}" for key, (name, _) in METHODS.items()],
             xlabel="Mean next-token KL (nats)")
    left.set_title("A   Change from clean predictions", loc="left", weight="bold", size=11, pad=12)

    others = [row for row in rows if row["method"] != "FM"]
    for i, row in enumerate(others):
        _, color = METHODS[row["method"]]
        rate = row["agreement"]
        right.barh(i, 1, color="#EDF1F4", height=.48)
        right.barh(i, rate, color=color, height=.48)
        inside = rate > .4
        right.text(rate + (-.025 if inside else .025), i, f"{rate:.1%}", va="center",
                   ha="right" if inside else "left", color="white" if inside else "#162D42", weight="bold")
    right.set(xlim=(0, 1), ylim=(len(others)-.5, -.5), yticks=range(len(others)),
              yticklabels=[METHODS[r["method"]][0] for r in others],
              xlabel=f"Share of {rows[0]['pairs']:,} prompt–layer pairs", xticks=np.linspace(0, 1, 5))
    right.xaxis.set_major_formatter(PercentFormatter(1))
    right.set_title("B   Exact set match with reconstruction", loc="left", weight="bold", size=11, pad=12)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.22)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"comparison.{ext}", dpi=300)
    plt.close(fig)


def main():
    # Define connected groups on the full corpus before excluding the pilot.
    cfg = Path("configs/qwen3_30b")
    labels = groups(read(cfg / "colon/type_annotation_test.json")["prompts"])
    pilot = read(cfg / "ablate/ablate_type_factorial_00.json")["prompts"]
    expected = set(labels) - set(pilot)
    for slug, (title, _) in MODELS.items():
        plot(slug, title, summarize(slug, labels, expected))


if __name__ == "__main__":
    main()
