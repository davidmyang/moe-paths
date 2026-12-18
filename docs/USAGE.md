# Reproduction guide

Run commands from the repository root with [uv](https://docs.astral.sh/uv/). The locked environment supports Python 3.12–3.14. The reference build used Python 3.13.5, NumPy 2.5.4 and Matplotlib 3.11.2.

## Pick a command

| Task | Command | Output |
| --- | --- | --- |
| Rebuild every figure and table after verifying inputs | `uv run --locked python -m reproduce` | `paperfigs/top1path/` and `figs/` |
| Render the three original post-ablation panels | `uv run --locked python -m plotting.plot_top1_shared` | `paperfigs/top1path/<model>_top1_on_type_post_ablate.{png,pdf}` |
| Compute the held-out sweep, local reconstruction and paired Qwen ablations | `uv run --locked python -m scripts.analysis.summarize_colon_rq1` | [Three plots and nine CSVs](../figs/colon/rq1/) |
| Compare four selection methods for each model | `uv run --locked python -m plotting.plot_comparison` | `figs/<model>/ablate/confirmation_450/comparison.{png,pdf}` and `methods.csv` |
| Plot the router mass correction | `uv run --locked python -m plotting.plot_mass_fit_kl --out figs/colon/mass_fit_kl` | `figs/colon/mass_fit_kl.{png,pdf}` |
| Render the five annotated examples | `uv run --locked python -m plotting.plot_rankings_examples --out figs/colon/token_examples` | `figs/colon/token_examples.{png,pdf}` |
| Refit the two shared paths and rewrite the six evaluation configs | `uv run --locked python -m scripts.analysis.build_colon_heldout` | `configs/qwen3_30b/heldout/rq1_type_fold{0,1}_part{0,1,2}.json` |

The plots read the checked-in compressed files directly. Reproduction overwrites generated plots and tables. Only the separate refit command rewrites configs. The complete build uses a headless renderer and a fixed PDF creation date. Font rendering and floating-point details can vary across platforms.

## Config catalog and source runs

The folder names under `configs/<model>/<category>/` mirror `data/<model>/<category>/`. Each job ID below identifies a saved run. [SHA256SUMS](../SHA256SUMS) lists every filename and digest.

| Config or input | Archived measurements |
| --- | --- |
| `ablate/ablate_top1_on_type.json` | `ablate/paths/paths_ablate_top1_on_type_<job>_ablate.json.gz` for OLMoE 9170528, Qwen 9170529 and DeepSeek 9171189. Use the post-mask route. |
| `colon/type_annotation_test.json` | `colon/sets/{greedy,utility}_type_annotation_*.json.gz` from OLMoE 9189931, Qwen 9193337 and DeepSeek 9228702. The Qwen refit also reads `colon/paths/paths_type_annotation_9047378.json.gz`. |
| Qwen `heldout/rq1_type_fold*_part*.json` | Six `heldout/rankings/rankings_rq1_type_*.json.gz` files, jobs 9235443–9235448. Each prompt is scored once. |
| `ablate/ablate_type_factorial_00.json` | Qwen pilot 9234833, 50 prompts. Reported separately. |
| `ablate/ablate_type_factorial_01.json` through `09.json` | `ablate/rankings/rankings_ablate_type_factorial_*.json.gz` for Qwen 9235412–9235420, OLMoE 9237805–9237813 and DeepSeek 9253726–9253734. The DeepSeek configs came from the original run archive. Qwen retries 9235434–9235442 omit the saliency control and are excluded. |
| `colon/{pathway_type_*,ablate_type_*,keep_*}.json` and `ablate/ablate_{top1,topsaliency}_on_type.json` | The [fixed-path table](../figs/colon/rq1/fixed_paths.csv) names the exact rankings file per row. It includes two later keep-top-1 runs, OLMoE 9280514 and DeepSeek 9280515. |
| `colon/pathway_type_*.json` | Mass fit pairs OLMoE 9199118 → 9229630 and DeepSeek 9228760 → 9229628 and 9228762 → 9229629. The [examples](../plotting/plot_rankings_examples.py) also use clock runs 9230130, 9230128 and 9218411. |

## Reading the results

KL is full-vocabulary next-token KL(clean ‖ intervention) in nats. The saved top-five lists illustrate individual prompts. All KL plots use the recorded full-distribution scores.

- The held-out curves pool 249 and 251 predictions. The bootstrap resamples groups within each fold, keeping fitted rankings fixed. The thresholds are descriptive.
- In the region figures, E, M and L mean the early, middle and late thirds. Combined labels denote unions. The left panel uses all 500 prompts. The right panel separates the pilot and confirmation batches.
- FM selects experts by greedy reconstruction of the clean weighted output at relative error ≤ 0.2. SM uses weighted output norm, GM uses gate weight and RM samples active experts. All four use the FM width at each prompt and layer. Set agreement ignores ordering. The matched-width comparison plots recompute the Qwen comparison and extend its layout to OLMoE and DeepSeek.
- The study uses 10,000 group bootstrap draws with seed 0. Groups link prompts sharing a function or argument name. There are 88 groups in the full corpus and 87 in the confirmation. The mass-fit comparison instead resamples prompts with the same draw count and seed.
- The held-out and confirmation experiments reuse the same corpus. See [the study results](RQ1_RESULTS.md) for interpretation and limitations.

## Running new experiments

These optional commands load a checkpoint. The Qwen FP8 runs used a GPU with compute capability of at least 8.9 and a 48 GB memory request. The DeepSeek loader enables `trust_remote_code` for its checkpoint. Review that modeling code before running DeepSeek.

Record post-ablation paths for OLMoE using the paper config.

```bash
uv run --locked --extra inference python -m scripts.trials.get_top_paths \
  --config configs/olmoe/ablate/ablate_top1_on_type.json --run-id repeat
```

The route is saved in `results/olmoe/ablate/paths/paths_ablate_top1_on_type_repeat_ablate.json`. The clean route omits the final `_ablate`.

Score one held-out shard or one matched-ablation shard on Qwen.

```bash
uv run --locked --extra inference python -m scripts.trials.run_experiment \
  --config configs/qwen3_30b/heldout/rq1_type_fold0_part0.json --run-id repeat

uv run --locked --extra inference python -m scripts.trials.run_experiment \
  --config configs/qwen3_30b/ablate/ablate_type_factorial_01.json --run-id repeat
```

These write `results/qwen3_30b/heldout/rankings/rankings_rq1_type_fold0_part0_repeat.json` and `results/qwen3_30b/ablate/rankings/rankings_ablate_type_factorial_01_repeat.json`. Pass multiple configs for the same model after `--config` to share a model load.

Fresh runs stay under ignored `results/` so they cannot silently replace the archived measurements. The current controller applies the router mass correction. The pre-correction comparisons use archived scores. The release excludes checkpoints, raw activation tensors and cluster logs.
