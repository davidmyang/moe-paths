"""Curated baseline vs steered top-5 tables from rankings JSON.

Default rows cover fitted type success, type-on-time (minute stays a minute),
and the Qwen time prompt where the top token becomes a Python type.
Writes PNG and PDF under --out (stem without extension).

  uv run python -m plotting.plot_rankings_examples --out figs/colon/token_examples
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from scripts.analysis.archive import read as load

# (label, rankings path, prompt index)
DEFAULT_ROWS = [
    (
        "OLMoE type-min on type",
        "data/olmoe/colon/rankings/rankings_type_min_9229630.json.gz",
        0,
    ),
    (
        "DeepSeek ε 0.1 on type",
        "data/deepseek_moe_16b/colon/rankings/rankings_type_eps0.1_9229629.json.gz",
        0,
    ),
    (
        "OLMoE type-min on time",
        "data/olmoe/colon/rankings/rankings_type_min_on_time_9230130.json.gz",
        0,
    ),
    (
        "DeepSeek ε 0.2 on time",
        "data/deepseek_moe_16b/colon/rankings/rankings_type_eps0.2_on_time_9230128.json.gz",
        None,  # resolve by prompt prefix below
    ),
    (
        "Qwen type-min on time",
        "data/qwen3_30b/colon/rankings/rankings_type_min_on_time_9218411.json.gz",
        None,
    ),
]

PROMPT_MATCH = {
    "DeepSeek ε 0.2 on time": "[06:",
    "Qwen type-min on time": "The ship sets sail at 04:",
}


def format_top5(pairs: list) -> str:
    tokens = [f"{tok!r} ({p:.2f})" for tok, p in pairs[:5]]
    return "\n".join("   ".join(tokens[i:i+2]) for i in range(0, len(tokens), 2))


def truncate_prompt(text: str, limit: int = 52) -> str:
    one = " ".join(text.split())
    # Preserve the final colon in a long prompt.
    excerpt = one if len(one) <= limit else "…" + one[-limit+1:]
    return textwrap.fill(excerpt, 25)


def resolve_index(doc: dict, label: str, index: int | None) -> int:
    if index is not None:
        return index
    prefix = PROMPT_MATCH[label]
    for i, row in enumerate(doc["prompts"]):
        if row["prompt"].startswith(prefix) or prefix in row["prompt"]:
            return i
    raise SystemExit(f"prompt not found for {label!r}: {prefix!r}")


def collect_rows(overrides: list[tuple[str, Path, int]] | None) -> list[list[str]]:
    table = [["Condition", "Prompt", "KL", "Baseline top-5", "Steered top-5"]]
    if overrides:
        specs = [(label, str(path), idx) for label, path, idx in overrides]
    else:
        specs = DEFAULT_ROWS
    for label, path, index in specs:
        doc = load(Path(path))
        i = resolve_index(doc, label, index)
        row = doc["prompts"][i]
        table.append([
            label,
            truncate_prompt(row["prompt"]),
            f"{row['kl']:.3f}",
            format_top5(row["baseline"]),
            format_top5(row["ablated"]),
        ])
    return table


def figure(out: Path, rows: list[list[str]]) -> None:
    # Wide table for five token columns of text.
    fig, ax = plt.subplots(figsize=(13.5, 0.8 + 0.65 * len(rows)), layout="constrained")
    ax.axis("off")
    ax.set_title(
        "Top five next tokens under a type-annotation pathway",
        loc="left", fontsize=10, weight="bold", pad=8,
    )
    table = ax.table(
        cellText=rows[1:],
        colLabels=rows[0],
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 2.8)
    # Column widths: condition, prompt, kl, baseline, steered.
    widths = [0.19, 0.19, 0.06, 0.28, 0.28]
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#e5e9ec")
        cell.set_linewidth(0.6)
        cell.set_width(widths[c])
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f3f5f6")
        else:
            cell.set_facecolor("white")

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
        help="Output stem, e.g. figs/colon/token_examples",
    )
    parser.add_argument(
        "--inp", type=Path, nargs="*", default=None,
        help="Optional rankings files; use with --index (one index per file)",
    )
    parser.add_argument(
        "--index", type=int, nargs="*", default=None,
        help="Prompt indices matching --inp",
    )
    parser.add_argument(
        "--label", nargs="*", default=None,
        help="Row labels matching --inp (default: file stem)",
    )
    args = parser.parse_args()

    overrides = None
    if args.inp:
        if not args.index or len(args.index) != len(args.inp):
            raise SystemExit("--index needs one value per --inp file")
        labels = args.label or [p.stem for p in args.inp]
        if len(labels) != len(args.inp):
            raise SystemExit("--label needs one value per --inp file")
        overrides = list(zip(labels, args.inp, args.index))

    figure(args.out, collect_rows(overrides))


if __name__ == "__main__":
    main()
