"""Mass-fit before/after next-token KL bars for the type-annotation pathway.

Reads mean_kl from paired rankings JSON files on the same 500 type prompts.
Writes PNG and PDF under --out (stem without extension).

  uv run python -m plotting.plot_mass_fit_kl --out figs/colon/mass_fit_kl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from scripts.analysis.archive import read as load
import numpy as np

# Same 500 type-annotation prompts. Before = unfitted keep; after = mass-fitted.
PAIRS = [
    (
        "OLMoE type-min",
        "data/olmoe/colon/rankings/rankings_type_min_9199118.json.gz",
        "data/olmoe/colon/rankings/rankings_type_min_9229630.json.gz",
    ),
    (
        "DeepSeek ε 0.2",
        "data/deepseek_moe_16b/colon/rankings/rankings_type_eps0.2_9228760.json.gz",
        "data/deepseek_moe_16b/colon/rankings/rankings_type_eps0.2_9229628.json.gz",
    ),
    (
        "DeepSeek ε 0.1",
        "data/deepseek_moe_16b/colon/rankings/rankings_type_eps0.1_9228762.json.gz",
        "data/deepseek_moe_16b/colon/rankings/rankings_type_eps0.1_9229629.json.gz",
    ),
]

BEFORE_COLOR = "#778695"
AFTER_COLOR = "#276373"


def bootstrap_mean(kls: list[float], seed: int = 0, draws: int = 10000) -> tuple[float, float]:
    """95% percentile interval for the mean over prompts."""
    arr = np.asarray(kls, dtype=float)
    n = len(arr)
    idx = np.random.default_rng(seed).integers(n, size=(draws, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def figure(out: Path) -> None:
    labels, before_means, after_means = [], [], []
    before_err, after_err = [], []
    for label, before_path, after_path in PAIRS:
        before = load(Path(before_path))
        after = load(Path(after_path))
        b_prompts = [row["prompt"] for row in before["prompts"]]
        a_prompts = [row["prompt"] for row in after["prompts"]]
        if b_prompts != a_prompts:
            raise SystemExit(f"prompt lists differ for {label}")
        if before["n_prompts"] != after["n_prompts"]:
            raise SystemExit(f"n_prompts differ for {label}")
        b_kls = [row["kl"] for row in before["prompts"]]
        a_kls = [row["kl"] for row in after["prompts"]]
        b_lo, b_hi = bootstrap_mean(b_kls)
        a_lo, a_hi = bootstrap_mean(a_kls)
        labels.append(label)
        before_means.append(before["mean_kl"])
        after_means.append(after["mean_kl"])
        before_err.append((before["mean_kl"] - b_lo, b_hi - before["mean_kl"]))
        after_err.append((after["mean_kl"] - a_lo, a_hi - after["mean_kl"]))

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.1, 3.15), layout="constrained")
    b_yerr = np.array(before_err).T
    a_yerr = np.array(after_err).T
    bars_b = ax.bar(
        x - width / 2, before_means, width, label="Before mass fit",
        color=BEFORE_COLOR, yerr=b_yerr, capsize=2, error_kw={"lw": 0.8},
    )
    bars_a = ax.bar(
        x + width / 2, after_means, width, label="After mass fit",
        color=AFTER_COLOR, yerr=a_yerr, capsize=2, error_kw={"lw": 0.8},
    )
    for bars, errors in ((bars_b, before_err), (bars_a, after_err)):
        for rect, (_, upper) in zip(bars, errors, strict=True):
            h = rect.get_height()
            ax.annotate(
                f"{h:.3f}", (rect.get_x() + rect.get_width() / 2, h + upper),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Next-token KL (nats)")
    ax.set_title("Next-token divergence before and after matching router mass", loc="left", fontsize=10, weight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(bottom=0, top=max(before_means) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e9ec", lw=0.6)
    ax.tick_params(labelsize=8, length=0)

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    print(out.with_suffix(".png"))
    print(out.with_suffix(".pdf"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True,
        help="Output stem, e.g. figs/colon/mass_fit_kl (writes .png and .pdf)",
    )
    args = parser.parse_args()
    figure(args.out)


if __name__ == "__main__":
    main()
