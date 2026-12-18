"""Recreate the three post-ablation modal paths from the paper."""
from pathlib import Path

import matplotlib.pyplot as plt

from MoE_control.registry import get_model_spec
from scripts.analysis.archive import read


# Checkpoint-specific jobs selected for the three original paper panels.
MODELS = {
    "olmoe": ("OLMoE", "9170528"),
    "qwen3_30b": ("Qwen3-30B", "9170529"),
    "deepseek_moe_16b": ("DeepSeek-MoE-16B", "9171189"),
}


def plot(slug, title, job):
    src = Path(f"data/{slug}/ablate/paths/paths_ablate_top1_on_type_{job}_ablate.json.gz")
    data = read(src)
    cfg = read(Path(f"configs/{slug}/ablate/ablate_top1_on_type.json"))
    spec = get_model_spec(data["model_id"])
    num_layers = len(spec["moe_layer_indices"])
    num_experts = spec["num_experts"]
    rows = data["per_layer"]
    if (spec["slug"] != slug or data["model_id"] != cfg["model_id"]
            or data["condition"] != "ablate" or str(data["run_id"]) != job
            or len(rows) != num_layers or [p["prompt"] for p in data["per_prompt"]] != cfg["prompts"]):
        raise ValueError(f"Unexpected post-ablation data in {src}")
    # Each layer has its own mode. The sequence need not occur on a single prompt.
    experts = [r["modal_top1"] for r in rows]
    shares = [r["top1_share"] for r in rows]
    fig, (ax, ax_share) = plt.subplots(
        2, 1, figsize=(11, 4.6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.4], "hspace": 0.08},
    )
    color = "C0"
    # line chart: modal top-1 expert per layer
    ax.plot(range(num_layers), experts, color=color, linewidth=2, marker="o", markersize=6,
            markeredgecolor="white", markeredgewidth=0.6, solid_joinstyle="round")
    ax.set_ylabel("Expert id")
    ax.set_ylim(-2, num_experts + 1)
    ax.set_yticks(range(0, num_experts + 1, 8))
    ax.grid(axis="y", alpha=0.2)
    ax.set_title(f"{title} type, after top-1 ablation (n={data['n_prompts']})", fontsize=10, loc="left")
    ax.tick_params(labelbottom=False)

    # bar chart directly below: top-1 share
    ax_share.bar(range(num_layers), shares, width=0.6, color=color, alpha=0.45)
    ax_share.set_ylabel("Top-1 shared \n fraction")
    ax_share.set_ylim(0, 1.05)
    ax_share.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_share.grid(axis="y", alpha=0.2)

    ax_share.set_xlabel("MoE layer")
    ax_share.set_xlim(-0.6, num_layers - 0.4)
    ax_share.set_xticks(range(num_layers))
    fig.align_ylabels([ax, ax_share])
    out = Path("paperfigs/top1path")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{slug}_top1_on_type_post_ablate.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    for slug, (title, job) in MODELS.items():
        plot(slug, title, job)


if __name__ == "__main__":
    main()
