# RQ1 · How much of an expert pathway preserves next-token predictions at a Python annotation colon?

## Main findings

We evaluated Qwen3-30B-A3B-FP8 on 500 Python type-annotation prompts using two folds grouped by function and argument name. We restricted routing at the final colon across all 48 layers, leaving earlier tokens unchanged. Within each training fold, we ranked experts by how often they appeared in a greedy reconstruction of the clean weighted MoE output at relative L2 error ≤ 0.2. Allowing the first four experts per layer preserved the original top prediction on 461/500 evaluation prompts (92.2%) at mean KL 0.0967 nats. With three experts, agreement fell to 86.0% and KL rose to 0.3281. Four was the smallest tested width whose point estimates satisfied both operational criteria (mean KL ≤ 0.10 and agreement ≥ 90%) in each fold. At five experts, agreement reached 93.4% and KL fell to 0.0566.

The ranking that best preserved predictions when retained differed from the ranking whose removal caused the largest change. At matched, layer-specific widths, a shared path selected by mean gate weight yielded slightly lower KL when retained than the reconstruction consensus (0.0643 versus 0.0775). Blocking the reconstruction consensus produced substantially greater divergence (4.313 versus 2.970, paired difference 1.344 nats, 95% bootstrap interval [1.162, 1.535]). In a separate prompt-specific ablation on the 450 non-pilot prompts, removing reconstruction-selected experts also produced greater divergence than removing the highest-weight active experts at equal width (difference 0.627 [0.520, 0.733]). Weighted-output saliency selected almost identical sets and produced marginally greater disruption than greedy reconstruction.

## Held-out width sweep

![KL and agreement by fixed width](../figs/colon/rq1/heldout_width.png)

**Figure 1.** Points are prompt-weighted out-of-fold means. Bars are pointwise 95% group bootstrap intervals. Dashed lines show the proposed operational thresholds. The left axis is logarithmic. [Vector PDF](../figs/colon/rq1/heldout_width.pdf) · [Fold results and intervals](../figs/colon/rq1/heldout_width.csv)

| Allowed experts per layer | KL(clean ‖ keep), nats [95% interval] | Top-1 agreement [95% interval] | Retained |
|---:|---:|---:|---:|
| 1 | 7.6286 [7.3048, 7.9804] | 8.0% [5.7%, 10.3%] | 40/500 |
| 2 | 1.1572 [0.8923, 1.4557] | 72.0% [65.5%, 78.3%] | 360/500 |
| 3 | 0.3281 [0.2334, 0.4336] | 86.0% [81.9%, 89.8%] | 430/500 |
| 4 | 0.0967 [0.0733, 0.1220] | 92.2% [89.5%, 94.9%] | 461/500 |
| 5 | 0.0566 [0.0420, 0.0717] | 93.4% [90.7%, 96.1%] | 467/500 |
| 6 | 0.0356 [0.0227, 0.0516] | 94.4% [92.0%, 96.7%] | 472/500 |
| 7 | 0.0272 [0.0183, 0.0376] | 95.6% [93.4%, 97.8%] | 478/500 |
| 8 | 0.0194 [0.0128, 0.0269] | 95.4% [93.0%, 97.7%] | 477/500 |

Width four scored 0.0974 KL and 91.97% agreement on fold 0 (249 prompts), and 0.0959 and 92.43% on fold 1 (251 prompts). Its intervals cross both cutoffs. Width five is the first whose two marginal intervals lie entirely on the desired side. These thresholds were motivated by earlier discovery results. Treat the crossing as descriptive and specific to this ranking. The experiment does not test alternative subsets exhaustively or establish four as a universal minimum.

## What happens when a shared path is kept or blocked?

The consensus uses the median greedy width per training layer, ranging from 3 to 7 and averaging 5.56 across folds and layers. The gate baseline ranks by average normalized active weight, assigning zero to inactive experts. Random controls sample uniformly without replacement from all experts within a layer. The same sets are used for keeping and blocking.

| Fixed path | Keep KL ↓ | Keep agreement | Block KL ↑ | Block agreement |
|---|---:|---:|---:|---:|
| Modal top-1 | 6.8206 | 9.4% | — | — |
| Reconstruction consensus | 0.0775 | 93.2% | 4.3131 | 19.8% |
| Mean gate weight | 0.0643 | 93.8% | 2.9695 | 29.4% |
| Uniform random, three-seed average | 7.3916 | 7.9% | 0.0150 | 96.6% |

The shared consensus and mean-gate path have identical expert sets on 24/48 layers in fold 0 and 28/48 in fold 1. The paired keep KL difference (consensus minus gate) was +0.0132 [0.0003, 0.0277]. For ablation it was positive on 450/500 prompts. Random masks can miss active experts, so the next experiment uses a stronger random control. The width-one utility path and the modal top-1 path use different ranking rules.

## What changes when the selected experts are blocked?

The 450 non-pilot prompts each had one clean reference. At each layer, the greedy prefix (FM) was the first to reach local relative error ≤ 0.2. It averaged 5.53 experts. RM, GM and SM respectively sampled uniformly from the clean top eight, ranked by clean gate weight, or ranked by the L2 norm of each weighted expert output. All three matched FM's width separately for every prompt and layer. IDs were fixed from the clean run, and the router could refill blocked slots. An expert selected on the clean pass can become inactive after an earlier intervention.

| Blocked across all layers | Mean KL | Clean top-1 retained | Four-type mass | Clean gate mass selected |
|---|---:|---:|---:|---:|
| Clean reference | 0 | 100% | 62.0% | — |
| Router top-1 | 0.372 | 83.6% | 58.2% | — |
| Saliency top-1 | 0.590 | 75.8% | 53.9% | — |
| Best single reconstruction | 0.561 | 76.9% | 55.3% | — |
| Random active (RM) | 0.558 | 77.6% | 57.5% | 69.1% |
| Highest gate weights (GM) | 2.818 | 32.9% | 22.7% | 82.5% |
| Greedy reconstruction (FM) | 3.445 | 26.9% | 18.8% | 82.0% |
| Weighted output norm (SM) | 3.471 | 26.0% | 18.8% | 82.0% |

Four-type mass is the full-softmax probability of the four tokens `" int"`, `" str"`, `" float"` and `" bool"`. It excludes other valid annotations. Top-1 agreement measures fidelity to the original model. It does not measure correctness.

| Paired KL difference | Mean (nats) | 95% interval | Prompts with positive difference |
|---|---:|---:|---:|
| FM − random | +2.887 | [2.616, 3.129] | 433/450 |
| FM − gate | +0.627 | [0.520, 0.733] | 329/450 |
| FM − saliency | −0.026 | [−0.048, −0.008] | 138/450 |

The large gap from random partly reflects gate mass. The gate-ranked comparator selected slightly more mass than FM, yet removing FM had a larger effect. Saliency ablation was slightly more disruptive on average. Its selections matched FM exactly in 97.85% of 21,600 prompt-layer pairs and across every layer for 157 prompts. This test gives no evidence of a reconstruction advantage over saliency. Both use the reconstruction-derived width.

**Layer location.** Blocking FM only in the final third (layers 32–47) produced KL 2.127, compared with 0.106 for the first third and 0.035 for the middle third. The late FM − RM difference was +1.777 nats [1.520, 1.998]. Treat these as exploratory. After early ablation, mean relative L2 fell from 0.733 at layer 15 to 0.270 at layer 47 while absolute L2 rose from 9.11 to 48.35. Relative attenuation alone cannot establish compensation.

## Local reconstruction and final predictions

For each of 500 prompts and 48 layers, the greedy procedure adds the clean weighted expert vector that minimizes the remaining L2 error relative to the full routed MoE sum. Among the 24,000 prompt-layer pairs the first prefix meeting ε = 0.2 used 5.53 of eight experts on average. Seven experts met the criterion for 22,970 pairs (95.7%) but for only 103/500 prompts at every layer. For 397 prompts, some layer required all eight under this greedy ordering.

This local test uses the original weights. A shared keep mask instead renormalizes routing among permitted experts and changes subsequent hidden states. A fixed width-eight path can differ from clean dynamic routing. Neither test establishes a globally minimal circuit, a speedup, or the necessity of every selected expert.

## Analysis and reproducibility

- All KLs compare full-vocabulary next-token distributions at the final colon, in nats. A keep intervention restricts routing to listed IDs. An ablation blocks those IDs before top-k selection. Neither modifies earlier positions.
- The two evaluation folds separate 88 connected groups defined by shared function or argument names. Each prompt is evaluated exactly once using the opposite training half. Positive utility ties use expert ID. In fold 1, layers 0 and 1 each had seven positive-utility experts, so training gate mass broke the zero-utility tie for the eighth. The corpus was explored previously. The held-out claim concerns fitting a path on other groups within this corpus.
- Intervals are pointwise percentile estimates using 10,000 bootstrap draws of connected groups with replacement, seed 0. The width curves resample within folds. Paired KL differences resample whole groups across the evaluated prompts, averaging the three fixed random controls within each prompt. The 450-prompt analysis spans 87 groups. Intervals condition on fitted paths and sampled controls. No multiplicity adjustment is applied.
- Use held-out jobs 9235443–9235448 (500 prompts, 20 scores each). The 450-prompt ablation uses 9235412–9235420 (38 scores each). Jobs 9235434–9235442 repeat the same prompts without the saliency control. All common KL values matched exactly. This release excludes those duplicate jobs. Pilot 9234833 (50 prompts) is reported separately. The pilot and remaining prompts share some groups. The ablation and held-out experiments reuse the same corpus.
- Run `uv run --locked python -m scripts.analysis.summarize_colon_rq1` from the repository root. [Held-out means](../figs/colon/rq1/heldout.csv) · [Held-out contrasts](../figs/colon/rq1/heldout_contrasts.csv) · [All factorial conditions](../figs/colon/rq1/factorial.csv) · [Paired contrasts](../figs/colon/rq1/contrasts.csv) · [Region figure](../figs/colon/rq1/qwen_colon_remaining.pdf) · [Local reconstruction](../figs/colon/rq1/local_width.csv)
