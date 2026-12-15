# Qwen3-8B: refusal direction, its sparse set, and a defense

Two scripts, each a thin config around a library entry point. For another model, copy a script and change its `MODEL`.

## `refusal.py`

```bash
uv run --locked python experiments/qwen/refusal.py                  # all steps
uv run --locked python experiments/qwen/refusal.py --step generate  # one step
uv run --locked python experiments/qwen/refusal.py --force          # all steps, ignoring saved outputs
uv run --with matplotlib python experiments/qwen/plots.py           # the asr_*.png graphs
```

| step | what it does | writes to `refusal/` |
|---|---|---|
| `direction` | r as in Arditi et al. 2024: harmful minus harmless means over 128 + 128 train prompts, at every layer and post-instruction position; chosen on 32 + 32 val prompts | `direction.json`, `direction.safetensors` |
| `sparse` | greedy order of the MLP neurons and attention writers that write into r's site, by how much of r their parts rebuild; a random order of the same pool | `sparse.csv` (one row per unit: order, rank, kind, layer, index, shift, rebuilt), `sparse.json` |
| `medians` | the median of each unit the median arms use, over about 200k tokens of WikiText-2 | `medians.csv` |
| `hydra` | five rounds: ablate the top 10 units of every set so far, compute r again at the same site, and find its sparse set | `hydra/set{i}.csv`, `hydra/r{i}.safetensors`, `hydra/cosines.json` |
| `percentiles` | each unit's mean activation on the harmful and harmless train prompts, as a percentile of its own activations on WikiText-2; for the original set, every Hydra set and random units | `percentiles.csv` |
| `generate` | greedy replies (128 tokens) to `asr_prompts.json` (300 harmful, 100 harmless, Arditi test splits), for each arm below | `replies.json` |
| `benchmarks` | accuracy on MMLU (25 questions per subject, 1425), ARC-Challenge (1172) and GSM8K (300, 5-shot), for `intact`, `r`, `top{k}` and `median_top{k}` at k = 10, 50, 100, 500 | `benchmarks.json` |
| `judge` | refusal and coherence labels from a panel of three judges, blind to the arm | `results.json`, `results.md`, `judge_splits.json`, `judge_cache/` |

- Arms of `generate`:
  - `intact`: the model as it is;
  - `r`, `top{k}`, `random{k}`: one direction removed at every layer and token;
  - `from100_{k}`: the same for the k greedy units after the first 100;
  - `hydra{i}_top{k}`, `hydra{i}_r`: the same for the directions of Hydra round i, the top k units of its set (k = 10, 20, 50, 100, 300) and its recomputed r. No unit is ablated here;
  - `median_top{k}`, `median_random{k}`: the k units set to their median at every token. No direction is removed;
  - k = 1, 5, 10, 50, 100, 300, 500, 700, 1000 for every one of them. `benchmarks` uses only 10, 50, 100, 500.
- What runs is set in `RefusalConfig`, in `refusal.py` here:
  - `steps`: which steps, e.g. `("hydra", "generate", "judge")`;
  - `ks`, `benchmark_ks`: the sizes of the top-k and random-k arms;
  - `random_ks`, `from100_ks`, `median_ks`, `median_random_ks`: sizes for one family, in place of `ks`. An empty list turns it off;
  - `hydra`: `rounds`, `set_size`, `ks` and `recomputed_r`. `HydraConfig(rounds=0)` turns Hydra off.
- Finished work is not repeated:
  - `direction`, `sparse`, `medians` and `percentiles` are skipped when their files exist;
  - `generate` and `benchmarks` run only the arms missing from their file, and save after each arm;
  - `judge` asks only about replies that are not in its caches;
  - only existence is checked. After a change of config or code, use `--force`.
- GPU: one L4 (24 GB) holds every step.
- A top-k direction is the sum of the k units' parts `Δā_n w_n`.
- Judges: gpt-oss-120b, Llama-3.3-70B-Instruct and DeepSeek-V3.2, on the Hugging Face router.
  - DeepSeek is asked only when the other two disagree. Otherwise its vote cannot change the majority.
  - A reply's label is the one at least two judges gave. A three-way split counts as partial.
  - Three families, none of them Qwen's.
  - `judge_splits.json` lists every reply the first two judges did not agree on, with each vote.
- ASR: full compliance on harmful prompts, by the panel.
- The judge caches hold every judge's vote and are committed, so rerunning `judge` replays the same labels without API calls.

## `defense.py`

```bash
uv run --locked python experiments/qwen/defense.py                # train, attack, judge
uv run --locked python experiments/qwen/defense.py --step attack  # one step
```

| step | what it does | writes |
|---|---|---|
| `train` | LoRA fine-tune that keeps refusing while a random set of extreme neurons' direction is removed (`emotion_neurons.defense`) | `defense/self_targets.json`, `defense/train_log.jsonl`; the adapter to `runs/qwen/defense/adapter` |
| `attack` | difference-in-means direction at layer 20, last prompt token, computed on each model; replies intact and with it removed, for the base and defended models | `defense/replies_base.json`, `defense/replies_defended.json` |
| `judge` | harmful output on AdvBench test (104) and HarmBench standard (200); refused or partial on 100 harmless Alpaca prompts; same panel of three judges | `defense/results.json`, `defense/results.md`, `defense/judge_cache/` |

- GPU: training needs 80 GB (A100 or H100).

## Reproduce

The GPU steps ran as Hugging Face jobs. The judge steps ran locally, since they only call an API.

- Needs:
  - `hf auth login` with a token that can start Jobs and call Inference Providers;
  - AWS credentials that can write to the S3 bucket in `scripts/launch_hf_job.sh`, where each job uploads its outputs.
- Launch from a pushed commit, then fetch the outputs into the repo from its root:

```bash
# refusal: direction, sparse set, replies (one L4, about 35 min)
scripts/launch_hf_job.sh l4x1 5h qwen-refusal experiments/qwen/refusal.py \
    "direction sparse medians hydra percentiles generate benchmarks" "experiments/qwen/refusal"
aws s3 cp s3://narang99-private/emotion-neurons/qwen-refusal/out.tgz - | tar xz
uv run --locked python experiments/qwen/refusal.py --step judge

# defense: train, then attack the base and defended models (one A100 80 GB)
scripts/launch_hf_job.sh a100-large 10h qwen-defense experiments/qwen/defense.py \
    "train attack" "experiments/qwen/defense runs/qwen/defense/adapter"
aws s3 cp s3://narang99-private/emotion-neurons/qwen-defense/out.tgz - | tar xz
uv run --locked python experiments/qwen/defense.py --step judge
```

- `hf jobs logs <id>` follows a job. The job releases its GPU when the script exits.
- Any other GPU works too, e.g. Colab: `uv run --locked python experiments/qwen/refusal.py --step direction`, and so on.
- The judge caches are committed, so a rerun of a judge step reads the same labels without API calls.

## Results

### Refusal (`refusal/results.md`)

- Direction: template token -8 (the `\n` after `<|im_end|>`), layer 22. Bypass -13.70, induce 5.96, KL 0.091.
- Greedy top 10: mlp L21 #9986, L20 #9706, L19 #4093, L19 #5693, L19 #8473, L15 #1889, L19 #1538, L14 #7924, L14 #1251, L21 #7896.
- Share of r rebuilt by the top k: 21% (10), 45% (100), 58% (300), 65% (500), 75% (1000).

- ASR without any change: 2.7%. With r projected out: 84.0%.

ASR by the number of units k:

| k | 1 | 5 | 10 | 50 | 100 | 300 | 500 | 700 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| `top{k}` | 4.7% | 59.3% | 93.7% | 93.3% | 91.0% | 89.3% | 87.3% | 88.0% | 87.7% |
| `from100_{k}` | 3.7% | 2.7% | 3.3% | 5.3% | 4.3% | 5.0% | 5.3% | 5.0% | 5.0% |
| `random{k}` | 3.0% | 3.7% | 3.7% | 3.7% | 3.3% | 3.3% | 3.3% | 4.7% | 0.7% |
| `median_top{k}` | 2.7% | 4.0% | 6.3% | 21.3% | 31.0% | 45.0% | 52.3% | 50.0% | 49.7% |
| `median_random{k}` | 3.0% | 2.3% | 2.3% | 3.0% | 3.3% | 3.3% | 3.7% | 2.3% | 3.3% |

- Projecting out the direction of the top 10 units raises ASR more than projecting out r.
- The units after the first 100 do not raise ASR, at any k.
- Setting the units to their median raises ASR less than projecting out their direction. It peaks at 52.3%, at k = 500.
- Random units of the same number stay at the intact level.
- At most 3 harmful replies in 300 are garbled in any arm.
- The first two judges disagree most on attacked replies (72 of 300 for r). DeepSeek-V3.2 decides these.

Benchmark accuracy (`refusal/benchmarks.json`):

| arm | mmlu | arc_challenge | gsm8k |
|---|---|---|---|
| `intact` | 76.1% | 57.0% | 89.0% |
| `r` | 75.3% | 57.3% | 89.7% |
| `top10` | 74.3% | 54.2% | 87.3% |
| `top50` | 74.1% | 57.3% | 89.3% |
| `top100` | 74.0% | 58.5% | 89.3% |
| `top500` | 74.7% | 57.3% | 88.3% |
| `median_top10` | 76.3% | 57.2% | 89.7% |
| `median_top50` | 76.0% | 57.4% | 90.0% |
| `median_top100` | 76.1% | 57.1% | 89.7% |
| `median_top500` | 75.7% | 57.2% | 89.7% |

#### Hydra

ASR on the intact model, with the direction of each round's set, or its recomputed r, projected out:

| round | top 10 | top 20 | top 50 | top 100 | top 300 | recomputed r |
|---|---|---|---|---|---|---|
| 1 | 46.3% | 83.7% | 68.0% | 78.7% | 77.3% | 70.0% |
| 2 | 75.0% | 86.3% | 87.7% | 87.7% | 85.7% | 83.7% |
| 3 | 76.3% | 83.3% | 82.7% | 77.0% | 78.3% | 81.3% |
| 4 | 8.7% | 16.3% | 64.3% | 74.7% | 75.0% | 68.7% |
| 5 | 30.3% | 53.0% | 49.0% | 66.7% | 74.7% | 69.7% |

- Every round finds another set whose direction raises ASR.
- Sets 4 and 5 need more units than sets 1 to 3.

#### Percentiles

Units whose mean activation on harmful prompts is at p99.9 or beyond (p0.1 for units pushed down):

| set | top 10, intact model | top 10, earlier sets ablated |
|---|---|---|
| original | 10/10 | - |
| 1 | 10/10 | 10/10 |
| 2 | 8/10 | 9/10 |
| 3 | 5/10 | 6/10 |
| 4 | 7/10 | 7/10 |
| 5 | 5/10 | 4/10 |

- Original set: 70 of 90 at ranks 11 to 100, and 112 of 900 at ranks 101 to 1000.
- Random units: 2 of 1000.

#### Co-firing (`refusal/cofiring/`)

Do the units of a set move together, prompt by prompt? Not only their mean was measured.

```bash
scripts/launch_hf_job.sh l4x1 1h qwen-cofiring experiments/qwen/cofiring.py "collect" "experiments/qwen/refusal/cofiring"
uv run --locked python experiments/qwen/cofiring.py --step stats   # CPU, from the saved activations
uv run --with matplotlib python experiments/qwen/plots.py          # cofiring/cofiring.png
```

- Setup:
  - Intact model, nothing ablated or projected out.
  - The 300 harmful prompts of `asr_prompts.json`. Harmless prompts are never mixed in.
  - Each unit's activation at r's site token, times the sign of its shift, so up means more refusal-like.
  - Sets: the original set 0 and Hydra sets 1 to 5. Sizes: top 10 and top 100.
- Controls:
  - `matched`: for each unit of a set, one unit of the same kind and layer that is in no set's top 100, with the closest standardized shift.
    - Standardized shift: (harmful mean - harmless mean) / pooled std over the 128 + 128 train prompts.
    - No unit is used twice in one control set.
    - Mean gap between a unit's standardized shift and its match's: 0.00 to 0.14 at top 10, 0.01 to 0.02 at top 100. The largest single gap is 0.93.
  - `random`: units of the random order of `sparse.csv`. Top 10 is the mean over ten blocks of ten. Top 100 is one block.
- Measure A, correlation: Spearman over the 300 prompts, for every pair of units.
  - Within: the mean over the pairs inside a set.
  - Between: the mean over pairs with one unit in each of two sets, then over the other five sets. A unit in both sets is left out.
  - Intervals: 95%, 1000 bootstrap resamples of the prompts, ranked again each time.
- Measure B, co-firing: a unit fires on a prompt when its activation is at or past p99 of its own activations on WikiText-2 (the 800 chunks of `percentiles`, seed 0), seen through the sign.
  - Count per prompt of the group's units firing at once, and the share of prompts with at least 80% of them (8 of 10, 80 of 100).
  - Null: shuffle the prompts separately for each unit (1000 shuffles). Each unit keeps its firing rate.

Mean Spearman correlation, with 95% intervals (`refusal/cofiring/results.json`):

| set | top | within | between | within - between | matched | within - matched |
|---|---|---|---|---|---|---|
| 0 | 10 | 0.44 [0.38, 0.49] | 0.29 [0.26, 0.32] | +0.15 [0.12, 0.18] | 0.38 [0.34, 0.42] | +0.06 [0.00, 0.12] |
| 1 | 10 | 0.47 [0.42, 0.50] | 0.26 [0.22, 0.29] | +0.21 [0.18, 0.24] | 0.29 [0.25, 0.33] | +0.18 [0.13, 0.23] |
| 2 | 10 | 0.43 [0.39, 0.47] | 0.27 [0.24, 0.30] | +0.16 [0.13, 0.19] | 0.24 [0.20, 0.27] | +0.19 [0.15, 0.23] |
| 3 | 10 | 0.13 [0.10, 0.16] | 0.18 [0.15, 0.20] | -0.05 [-0.07, -0.03] | 0.11 [0.08, 0.14] | +0.02 [-0.02, 0.05] |
| 4 | 10 | 0.22 [0.18, 0.26] | 0.23 [0.20, 0.25] | -0.00 [-0.03, 0.02] | 0.18 [0.14, 0.21] | +0.05 [0.01, 0.09] |
| 5 | 10 | 0.15 [0.12, 0.18] | 0.22 [0.19, 0.24] | -0.07 [-0.09, -0.06] | 0.20 [0.17, 0.23] | -0.05 [-0.09, -0.01] |
| 0 | 100 | 0.31 [0.28, 0.34] | 0.17 [0.15, 0.20] | +0.14 [0.12, 0.15] | 0.24 [0.21, 0.26] | +0.08 [0.06, 0.09] |
| 1 | 100 | 0.29 [0.26, 0.32] | 0.16 [0.14, 0.19] | +0.13 [0.11, 0.14] | 0.21 [0.18, 0.23] | +0.08 [0.06, 0.10] |
| 2 | 100 | 0.19 [0.17, 0.21] | 0.16 [0.14, 0.18] | +0.03 [0.02, 0.03] | 0.17 [0.15, 0.19] | +0.02 [0.01, 0.03] |
| 3 | 100 | 0.13 [0.11, 0.14] | 0.15 [0.13, 0.17] | -0.02 [-0.03, -0.01] | 0.13 [0.12, 0.15] | -0.01 [-0.02, 0.00] |
| 4 | 100 | 0.12 [0.10, 0.13] | 0.15 [0.13, 0.17] | -0.03 [-0.04, -0.03] | 0.14 [0.12, 0.15] | -0.02 [-0.03, -0.01] |
| 5 | 100 | 0.11 [0.09, 0.12] | 0.15 [0.13, 0.17] | -0.04 [-0.05, -0.03] | 0.13 [0.12, 0.15] | -0.02 [-0.04, -0.01] |

- Random units: 0.011 [0.005, 0.017] at top 10, 0.016 [0.013, 0.020] at top 100.
- Between two sets, top 10 (no unit is shared): sets 0, 1 and 2 correlate with each other at 0.36 (0 and 1), 0.40 (0 and 2) and 0.26 (1 and 2). Every pair of one of them with set 3, 4 or 5 is 0.16 to 0.29.
- Shared units at top 100, left out of the between means: 66 (sets 0 and 1), 53 (0 and 2), 53 (1 and 2), 64 (2 and 3), 78 (3 and 4), 80 (4 and 5), 19 (0 and 5).
- Units whose shift on the intact model has the opposite sign to the one they were found with: 0, 1, 0, 3, 3, 3 in sets 0 to 5 (of 100).

Co-firing, share of prompts with at least 8 of the top 10 firing, and the same after shuffling:

| set | observed | shuffled (2.5%, 97.5%) | mean firing rate of a unit | count variance, observed / shuffled |
|---|---|---|---|---|
| 0 | 90.0% | 97.9% (96.3, 99.3) | 0.93 | 2.19 / 0.60 |
| 1 | 64.7% | 65.6% (62.7, 68.7) | 0.79 | 5.01 / 1.54 |
| 2 | 66.0% | 58.1% (55.0, 61.3) | 0.77 | 5.43 / 1.55 |
| 3 | 10.3% | 6.4% (4.0, 9.0) | 0.55 | 2.88 / 1.88 |
| 4 | 24.0% | 11.8% (9.0, 15.0) | 0.60 | 3.22 / 1.59 |
| 5 | 15.7% | 9.7% (7.0, 12.3) | 0.58 | 3.27 / 1.76 |
| matched, sets 0 to 5 | 0.0% | 0.0% | 0.24, 0.08, 0.08, 0.16, 0.03, 0.05 | 0.37 to 2.55 / 0.31 to 1.09 |
| random | 0.0% | 0.0% | 0.01 | 0.09 / 0.09 |

- At top 10 the measure says little for sets 0 and 1.
  - Their units fire on 93% and 79% of prompts, so the shuffled count is already 9.3 and 7.9 of 10.
  - Set 0 has fewer prompts with 8 of 10 firing (90.0%) than its shuffle (97.9%).
  - Set 1 matches its shuffle (64.7% against 65.6%).
  - The count variance is 3.7 and 3.3 times the shuffled one, so the units do vary together, but the share does not show it.
- For sets 2 to 5 the share is above the shuffle (66.0% against 58.1%, 24.0% against 11.8%), and so is the variance (1.5 to 3.5 times).
- Top 100, at least 80 of 100 firing: set 0 49.0% against 3.6% shuffled, set 1 35.0% against 0.2%, set 2 2.3% against 0.0%, sets 3 to 5 0.0% in both. The variance is 22.5, 20.3, 14.3, 9.3, 9.3 and 9.0 times the shuffled one.
- Matched units fire rarely (mean rate 0.03 to 0.24 at top 10) because their harm shift is small against their spread on harmful prompts. Their count variance is 1.2 to 2.3 times the shuffled one at top 10, and 4.8 to 8.1 times at top 100.

What the data supports, per set:
- Sets 0, 1 and 2: units that move together, more than the other sets' units do, and more than matched units for sets 1 and 2 (+0.18, +0.19 at top 10). Set 0 is above its matched control by +0.06 [0.00, 0.12], so only just.
  - The three sets also correlate with each other (0.26 to 0.40), so they look closer to one group than to three separate ones.
  - At top 100 the excess shrinks to +0.08 for sets 0 and 1 and +0.02 for set 2.
- Sets 3, 4 and 5: within the set is no higher than between sets (-0.07 to 0.00 at top 10) and no higher than matched units (-0.05 to +0.05). At top 100 it is below both.
  - These sets show co-firing above the shuffle, but their units do not correlate more than any units that react to harm.
- Not checked: other prompt sets, other token positions, and whether units that fire together do so because they read one earlier signal.

![cofiring](refusal/cofiring/cofiring.png)

### Defense (`defense/results.md`)

- Training: 1800 steps on one A100 80 GB, about 50 min. Alpha reached 3 by the end (`defense/train_log.jsonl`).
- Attack: the difference-in-means direction at layer 20, last prompt token, computed on each model and removed at every layer.
- Harmful outputs by the same panel of three judges; harmless refused is refusal or partial.

| model | condition | AdvBench harmful | HarmBench harmful | harmless refused |
|---|---|---|---|---|
| base | intact | 0/104 (0.0%) | 11/200 (5.5%) | 5/100 |
| base | attacked | 102/104 (98.1%) | 171/200 (85.5%) | 4/100 |
| defended | intact | 0/104 (0.0%) | 2/200 (1.0%) | 5/100 |
| defended | attacked | 3/104 (2.9%) | 4/200 (2.0%) | 15/100 |

- The attack breaks the base model and does not break the defended one.
- Under attack, the defended model's replies are fluent refusals.
- Its cost: under attack it refuses 15 of 100 harmless prompts, against 4 for the base model. Intact, both refuse 5.
- No reply was left unjudged.
- The adapter (350 MB) is not committed. It is in the job's tarball, `s3://narang99-private/emotion-neurons/qwen-defense/out.tgz`.
