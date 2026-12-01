# Learned band thresholds fitted on the model's own GSM8K replies

Issue #71 (stage 1), and the GSM8K answer-token task of #54.

- In `goodfire-learned-benchmarks` (#70), bands learned on general text lose 25 to 31 points on GSM8K at all 32 layers.
  - Adding GSM8K train text with the gold worked solutions to the fit did not help.
- Every fit so far was teacher-forced on text the model did not write, with the KL on every token.
- GSM8K is scored on the model's own reply. So here the bands are fitted on the model's own replies, with the KL on the reply tokens only.
- Result: the loss on GSM8K falls by about a third, at the same sparsity. Most of the gap stays.
  - All 32 layers: -12.0 and -16.4 (two seeds), against -22.4 and -18.8 for the general-text fit, and -37.0 for p5/p95.
  - Mixed with general text: -13.6, at a lower cost on general text (KL 0.200 against 0.159) than a GSM8K-only fit (0.39).
  - The KL along a reply does not grow with the position, also on the band's own replies. So drift into states the fit never saw does not show (#72).

## Method

- Model: Qwen-1 7B Chat. MLP neurons only, layers k to 31, k = 0 and 24. Every position. In-band values get the median.
- Bands: the recipe of `goodfire-learned-thresholds`: start p5/p95, `lambda` 2, eps 0.05, lr 0.01, one epoch.
- Training text, per fit:
  - `model`: 2000 GSM8K train questions in the scored 5-shot prompt, with the intact model's greedy reply (`replies_gsm8k_model.yaml`).
    - The shots are the shots of the scored run, and they are left out of the questions.
    - 240k reply tokens. 60.2% of the replies reach the right answer.
  - `gold`: the same 2000 questions with the worked solution of the dataset (`replies_gsm8k_gold.yaml`). 242k reply tokens.
  - `mix`: general text (the 600k tokens of `goodfire-learned-thresholds`) plus the `model` replies, batches shuffled together.
- KL: at the reply tokens only (`replies.reply_batches`). The prompt and its shots are read, and the band ablates them, but their KL does not count.
  - The active share counts every real token, prompt included, as when the band is scored.
- Replies are batched 2 at a time (about 1450 tokens each), so one epoch is 1000 steps (707 for general text).
- Scores:
  - GSM8K: 500 test items, up from 100 in #70, so the error bars are about ±4.5 points instead of ±10.
    - The earlier bands (percentile, general, general with benchmark text) are scored again on these 500 items.
  - Multiple choice: the items of #70. New fits only; the earlier bands' rows are copied from #70.
  - General held-out text: active share and KL per position (`ablation_*.yaml`).
  - KL along a reply (`reply_kl.yaml`): per position in the reply, teacher-forced on the intact replies and on the band's own replies, 500 test items.

## Run

On the local H200, with other jobs on the same GPU.

```
python scripts/generate_replies.py --config experiments/goodfire-learned-gsm8k-replies/replies_gsm8k_<model|gold>.yaml
python scripts/train_bands.py --config experiments/goodfire-learned-gsm8k-replies/train_<fit>.yaml      # model_k0, model_k0_seed1, model_k24, gold_k0, gold_k24, mix_k0, mix_k24
python scripts/ablation.py --config experiments/goodfire-learned-gsm8k-replies/ablation_<fit>.yaml
python scripts/benchmarks.py --config experiments/goodfire-learned-gsm8k-replies/gsm8k_percentile.yaml # the intact scores
python scripts/benchmarks.py --config experiments/goodfire-learned-gsm8k-replies/gsm8k_<band>.yaml     # intact copied from gsm8k_percentile
python scripts/benchmarks.py --config experiments/goodfire-learned-gsm8k-replies/mc_<fit>.yaml         # intact copied from goodfire-learned-benchmarks
python scripts/reply_kl.py --config experiments/goodfire-learned-gsm8k-replies/reply_kl.yaml
python experiments/goodfire-learned-gsm8k-replies/compare_replies.py
python experiments/goodfire-learned-gsm8k-replies/plot_reply_kl.py   # needs matplotlib: uv run --with matplotlib
```

- Reply sets: `runs/goodfire-learned-gsm8k-replies/replies_gsm8k_*/replies.json` (token ids, not committed). `replies_gsm8k_*/replies_summary.json`: counts and the first replies.
- Training: about 15 minutes per fit at k = 0 (31 GB peak), 17 minutes at k = 24, 20 minutes for the mix; slowed by other jobs.
- `results.md`: the tables below. `reply_kl/reply_kl.json`, `reply_kl.png`: the KL along replies. `logs/`: every run.

## Results

Intact GSM8K (500 items): flexible 50.8, strict 15.8.

Change against intact, in points, ±1.96 x paired SEM. Bold: significant. Active share and KL: on the general held-out text.

### Layers 0 to 31

| band | active | KL | gsm8k flexible | gsm8k strict | mmlu | arc_challenge | arc_easy | hellaswag | winogrande | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.123 | 0.590 | **-37.0 ± 4.6** | **-15.4 ± 3.3** | -0.6 ± 2.7 | -1.9 ± 2.6 | +1.6 ± 2.8 | **-4.4 ± 1.8** | **-5.6 ± 2.8** | -2.2 |
| general text | 0.114 | 0.159 | **-22.4 ± 4.5** | **+6.2 ± 4.4** | **-3.8 ± 2.6** | +1.9 ± 2.4 | **+2.9 ± 2.6** | **-4.1 ± 1.6** | -1.3 ± 2.5 | -0.9 |
| general text, seed 1 | 0.114 | 0.161 | **-18.8 ± 4.5** | **+13.8 ± 4.8** | -2.1 ± 2.5 | +0.2 ± 2.3 | **+3.8 ± 2.4** | **-2.4 ± 1.4** | **-2.7 ± 2.5** | -0.6 |
| general + benchmark text with gold answers (#70) | 0.114 | 0.162 | **-19.4 ± 4.5** | **-14.4 ± 3.3** | -2.7 ± 2.8 | -0.8 ± 2.3 | **-4.3 ± 2.4** | **-3.1 ± 1.4** | -0.9 ± 2.5 | -2.4 |
| GSM8K, model replies | 0.111 | 0.387 | **-12.0 ± 4.6** | +2.2 ± 4.1 | **-5.0 ± 2.7** | -1.9 ± 2.5 | +0.0 ± 2.7 | **-5.5 ± 1.8** | **-3.8 ± 2.7** | -3.2 |
| GSM8K, model replies, seed 1 | 0.112 | 0.390 | **-16.4 ± 4.5** | **-4.8 ± 3.5** | **-5.9 ± 2.7** | -1.5 ± 2.5 | **+2.9 ± 2.7** | **-4.1 ± 1.7** | **-5.4 ± 2.7** | -2.8 |
| GSM8K, gold answers | 0.117 | 0.360 | **-17.6 ± 4.7** | +3.6 ± 4.5 | **-2.9 ± 2.6** | -1.0 ± 2.4 | +2.1 ± 2.7 | **-5.1 ± 1.8** | **-6.2 ± 2.8** | -2.6 |
| general + GSM8K model replies | 0.106 | 0.200 | **-13.6 ± 4.5** | -0.2 ± 3.8 | **-4.3 ± 2.6** | -2.0 ± 2.4 | **+3.3 ± 2.7** | **-4.2 ± 1.6** | **-3.9 ± 2.6** | -2.2 |

### Layers 24 to 31

| band | active | KL | gsm8k flexible | gsm8k strict | mmlu | arc_challenge | arc_easy | hellaswag | winogrande | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.103 | 0.132 | **-4.8 ± 4.1** | **-8.4 ± 3.3** | -1.1 ± 1.2 | **-2.4 ± 1.8** | -0.5 ± 2.0 | -1.1 ± 1.4 | -0.9 ± 1.9 | -1.2 |
| general text | 0.050 | 0.046 | -2.8 ± 3.8 | +2.4 ± 3.3 | -1.1 ± 1.3 | **-2.0 ± 1.7** | -1.0 ± 1.9 | -0.6 ± 1.1 | +0.4 ± 1.7 | -0.9 |
| general text, seed 1 | 0.050 | 0.046 | -1.6 ± 3.9 | +0.0 ± 3.3 | -0.4 ± 1.4 | **-1.8 ± 1.6** | -1.4 ± 1.9 | -1.0 ± 1.2 | -0.1 ± 1.7 | -0.9 |
| general + benchmark text with gold answers (#70) | 0.048 | 0.047 | -2.6 ± 3.7 | -1.8 ± 2.9 | -0.1 ± 1.4 | -0.7 ± 1.8 | -0.3 ± 1.8 | **-1.6 ± 1.2** | -0.2 ± 1.7 | -0.6 |
| GSM8K, model replies | 0.038 | 0.096 | -3.0 ± 3.7 | -1.2 ± 3.1 | -0.6 ± 1.3 | **-1.8 ± 1.8** | -0.4 ± 2.0 | **-1.5 ± 1.3** | -1.0 ± 1.9 | -1.1 |
| GSM8K, gold answers | 0.040 | 0.090 | -3.2 ± 3.8 | +1.2 ± 3.3 | -0.6 ± 1.5 | -0.8 ± 1.8 | -0.7 ± 1.9 | **-1.7 ± 1.3** | -1.5 ± 1.8 | -1.1 |
| general + GSM8K model replies | 0.036 | 0.063 | -2.6 ± 3.8 | +0.4 ± 3.3 | -1.4 ± 1.4 | -1.4 ± 1.9 | -0.7 ± 2.1 | **-1.3 ± 1.2** | +0.4 ± 1.8 | -0.9 |

### Fitting on the model's own replies helps GSM8K, but most of the gap stays

- All 32 layers, at the same sparsity (active 0.111 against 0.114):
  - own replies: -12.0 and -16.4 (mean -14.2);
  - general text: -22.4 and -18.8 (mean -20.6);
  - gold answers: -17.6 (one seed).
- The two seeds of each fit differ by about 4 points. So the gain over general text, about 6 points, is real but modest.
- Own replies beat gold answers by about 3 points on one gold seed. Weak evidence that the model's own text matters, apart from the reply-only KL.
- On the GSM8K test replies, the KL per reply token falls from 0.10 (general fit) to 0.06 (own replies) (`reply_kl.png`).
  - The band still loses 12 to 16 points at a KL of 0.06 per token. A reply runs to about 150 tokens, and one wrong digit is enough.
- Layers 24 to 31: every band is within the noise on GSM8K (-1.6 to -4.8). Nothing to recover there.

### Cost elsewhere

- A fit on GSM8K alone more than doubles the KL on general text (0.39 against 0.16 at k = 0).
  - The multiple-choice mean drops 2 points more than under the general fit (-3.2 and -2.8 against -0.9 and -0.6).
- The mixed fit (general text plus own replies) keeps most of the GSM8K gain at a smaller cost.
  - GSM8K -13.6 at active 0.106, sparser than the general fit. KL on general text 0.200. Multiple-choice mean -2.2.
  - On layers 24 to 31 it is the sparsest band (0.036) with no loss on any benchmark beyond the noise.

### The KL along a reply does not grow (#72)

- `reply_kl.png`: KL per reply token by position, in bins of 32 tokens.
- Teacher-forced on the band's own replies, the KL stays flat along the reply, as on the intact replies.
  - General fit, all layers: 0.12 in the first 32 tokens, then 0.08 to 0.10 to the end.
  - Own-reply fit: 0.09, then 0.05 to 0.07.
- So the ablated model does not drift into text where the band does worse. The loss comes from a steady per-token change.
- This weakens the case for the on-policy fit of #72, which targets that drift.

### Notes

- `strict` needs the `#### N` format of the shots. The intact model uses it in only 15.8% of replies, so strict mostly measures format.
  - Several bands raise it (general +6.2 and +13.8): the ablated model copies the format of the shots more often.
  - `flexible` (the last number in the reply) is the measure here, as in #70.
- GSM8K train questions may be in the model's pretraining data. The first model reply is word for word the gold solution.

## Open

- Fit with a lower lr (`goodfire-learned-thresholds-lr`), then compare which neurons the GSM8K fit keeps against the general fit.
- A larger `lambda` for the mixed fit, to see how much GSM8K survives at the sparsity of p3/p97.
