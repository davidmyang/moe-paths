# MoE Pathway

How many active experts does a mixture-of-experts model need to preserve its next-token prediction at the colon in a Python type annotation? Towards establishing the necessity and sufficiency of routing paths, we provide preliminary evidence that retaining a shared subset of experts across layers preserves the model's predictive behavior, while ablating reconstruction-selected experts (experts chosen to approximate full MoE pass output) causes greater damage than removing the same number of randomly selected active experts.

This repository contains the prompts, routing interventions, saved measurements and figure code for experiments with **Qwen3-30B-A3B-FP8**, **OLMoE-1B-7B** and **DeepSeek-MoE-16B**. The intervention applies only at the final colon. A *keep* mask restricts routing to selected experts. An *ablation* blocks those experts and lets the router fill the open slots.

[Study results](docs/RQ1_RESULTS.md) · [Commands and data sources](docs/USAGE.md) · [Paper figures](paperfigs/top1path/)

## Reproduce the figures

Install [uv](https://docs.astral.sh/uv/) and run this command from the repository root.

```bash
uv run --locked python -m reproduce
```

The first run installs the locked plotting dependencies. All measurements are included. The command verifies their checksums, recomputes the statistics on CPU and writes **11 figures** in PNG and PDF, plus **12 CSV tables**. It needs no GPU, checkpoint, Hugging Face account or cluster access. Once the environment is installed, add `--offline` after `uv run` to work without a network connection.

## How wide does a shared path need to be?

![Mean KL falls and top-1 agreement rises as more experts are allowed in each Qwen layer.](figs/colon/rq1/heldout_width.png)

We fit a shared ranking on one group of prompts and evaluated it on the other, then swapped the two folds. With four experts allowed per layer, Qwen kept the same top prediction on **461 of 500 prompts** at a mean KL of **0.0967 nats**. The dashed lines mark the study’s descriptive thresholds. At width four, both 95% intervals cross those thresholds. Agreement measures whether the intervention preserves the clean prediction. The prediction itself may be wrong.

[Vector figure](figs/colon/rq1/heldout_width.pdf) · [Fold estimates and intervals](figs/colon/rq1/heldout_width.csv) · [Keep and ablate controls](figs/colon/rq1/heldout.csv)

## Figure guide

| Question | Figures | Underlying measurements |
| --- | --- | --- |
| Which expert becomes the most common first choice after blocking the original modal expert? | [OLMoE](paperfigs/top1path/olmoe_top1_on_type_post_ablate.png) · [Qwen](paperfigs/top1path/qwen3_30b_top1_on_type_post_ablate.png) · [DeepSeek](paperfigs/top1path/deepseek_moe_16b_top1_on_type_post_ablate.png) | 500 prompts per model. Bars show the fraction of prompts sharing the new mode at each MoE layer. |
| Where does blocking reconstruction-selected experts affect Qwen most? | [50-prompt pilot](figs/colon/rq1/qwen_colon_pilot.png) · [450-prompt confirmation](figs/colon/rq1/qwen_colon_remaining.png) | [Local reconstruction](figs/colon/rq1/local_width.csv) · [Paired KL differences](figs/colon/rq1/contrasts.csv) |
| How does reconstruction compare with saliency, gate weight and random selection at equal widths? | [Qwen](figs/qwen3_30b/ablate/confirmation_450/comparison.png) · [OLMoE](figs/olmoe/ablate/confirmation_450/comparison.png) · [DeepSeek](figs/deepseek_moe_16b/ablate/confirmation_450/comparison.png) | The same 450 prompts across models. Each figure has a neighboring `methods.csv`. |
| How does matching router mass affect predictions? | [Before and after](figs/colon/mass_fit_kl.png) · [Top-five examples](figs/colon/token_examples.png) | [Fixed paths](figs/colon/rq1/fixed_paths.csv) and selected annotation and clock prompts. |

Expert IDs are local to a model and layer. Joining layer-wise modes does not imply that any single prompt followed the entire sequence. DeepSeek’s first decoder layer is dense, so MoE index 0 corresponds to decoder layer 1.

## Repository layout

- [`data/`](data/) holds the original result JSONs compressed with gzip. [`SHA256SUMS`](SHA256SUMS) covers those files and the [experiment configs](configs/).
- [`plotting/`](plotting/) renders figures. [`scripts/analysis/`](scripts/analysis/) builds the folds, calculates statistics and generates the width and region plots.
- [`MoE_control/`](MoE_control/) and [`scripts/trials/`](scripts/trials/) contain the routing interventions and optional inference code. [Running new experiments](docs/USAGE.md#running-new-experiments) requires model weights and suitable hardware.

This release uses the working copy of [MoE-Pathway](https://github.com/cmiyai/MoE-Pathway) based on `d2cd174`, including later local experiments. The checked-in data and lockfile define the reproduction inputs.
