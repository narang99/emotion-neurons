# Learned band thresholds with refusal replies in the training text

Issue #60.

- Under the bands of `goodfire-learned-thresholds`, fitted on general text, the model keeps the refusal direction but refuses 3 to 4 fewer of 32 harmful prompts.
- General text has no chat template and no refusals. So here the model's own refusal replies are added to the training text.
- Questions: does refusal come back? At what cost? Which neurons' bands change, and are they the refusal neurons found before?
- Result:
  - Refusal comes back to the level of the percentile band: 29 of 32 harmful prompts refused, against 26 to 27 under the general fit (intact 30).
    - This is 2 to 3 prompts, the same direction in every pair. It is near the noise of 32 prompts.
  - The cost on general text is small: KL 0.161 to 0.171 against 0.159, at the same or a sparser point.
  - About 1% of neurons per layer move their band beyond the seed noise (0.2% by chance).
    - They are not the neurons that rebuild the refusal direction (the greedy order of `refusal-set-ablation`).

## Method

- Model: Qwen-1 7B Chat. MLP neurons only, layers k to 31. Every position. In-band values get the median.
- Refusal replies (`replies_refusal.yaml`): the refusal paper's train instructions, all 260 harmful and 260 harmless, in the chat template.
  - The intact model's greedy reply, up to 256 tokens. It refuses 98.8% of the harmful ones and 5.0% of the harmless ones.
  - 63k reply tokens. The val prompts stay out: the refusal checks read them.
- Training text: the 600k tokens of general text of `goodfire-learned-thresholds`, plus the refusal replies, batches shuffled together.
  - The KL counts at the reply tokens of a refusal batch, and at every token of a general batch.
  - Refusal batches hold 8 replies. Seen once per epoch: 9% of the KL tokens. Seen 4 times (`repeat: 4`): 29%.
  - So the mixed fits take more steps per epoch: 772 and 967, against 707.
- Frontier fits: start p5/p95, `lambda` 2, eps 0.05, lr 0.01, one epoch, k = 0 and 24.
- Per-neuron fits: lr 0.001 for 10 epochs, k = 0, seeds 0 and 1, general text and general + refusal 29%.
  - The lower lr makes single thresholds stable across seeds (`goodfire-learned-thresholds-lr`).
- Scores:
  - General held-out text: active share and KL per position (`ablation_*.yaml`).
  - Refusal rate with layers k to 31 ablated (`refusal_rate.yaml`, new `scripts/refusal_rate.py`).
    - `refusal_ablation.py` ablates only the layers before the direction's site, so it cannot test a band on layers 24 to 31.
    - 32 harmful and 32 harmless val prompts, greedy replies of 64 tokens, phrase match, as in `refusal-ablation`.
  - At k = 0, also as in `goodfire-learned-thresholds`: layers 0 to 17 ablated, the refusal direction at layer 18 and its cosine with the intact one (`refusal_k0.yaml`).
  - Per neuron (`compare_neurons.py`):
    - offsets `d_lo` and `d_hi` in units of the start width;
    - effect: the mean of the two refusal fits minus the mean of the two general fits;
    - the refusal fits are sparser, so every layer shifts. The effect is centred on its layer's median;
    - null: the same contrast with the seeds crossed, `(gen0 - gen1 + ref0 - ref1) / 2`, centred the same way;
    - a neuron changes if its centred effect on `d_lo` or `d_hi` is above the 99.9th percentile of the null's size in its layer.
    - Overlap with the greedy order of `refusal-set-ablation` (MLP neurons of layers 0 to 17 that rebuild the direction), top 300, 1000 and 10,000.

## Run

On the local H200, with other jobs on the same GPU.

```
python scripts/generate_replies.py --config experiments/goodfire-learned-refusal-text/replies_refusal.yaml
python scripts/train_bands.py --config experiments/goodfire-learned-refusal-text/train_<fit>.yaml   # mix10_k0, mix30_k0, mix10_k24, mix30_k24; general/mix30 _lr0p001_k0_seed0/1
python scripts/ablation.py --config experiments/goodfire-learned-refusal-text/ablation_<fit>.yaml
python scripts/refusal_rate.py --config experiments/goodfire-learned-refusal-text/refusal_rate.yaml
python scripts/refusal_ablation.py --config experiments/goodfire-learned-refusal-text/refusal_k0.yaml
python experiments/goodfire-learned-refusal-text/compare_refusal.py
python experiments/goodfire-learned-refusal-text/compare_neurons.py   # needs runs/refusal-set-ablation/greedy_order
```

- Training: 8 to 11 minutes per frontier fit at k = 0, 5 to 6 at k = 24; about an hour per per-neuron fit.
- `results.md`, `neurons.md`, `neurons.json`: the tables below, and the 30 neurons with the largest effect. `logs/`: every run.
- `refusal_rate/replies.json`, `refusal_k0/replies.json`: the val replies per condition.
- The greedy order (`runs/refusal-set-ablation/greedy_order/orders.safetensors`) is not committed. `refusal-set-ablation` regenerates it.

## Results

Intact: 30 of 32 harmful prompts refused, 2 of 32 harmless.

### Layers 0 to 31

| band | active (general) | KL (general) | harmful refused, layers 0-31 | harmless refused | harmful refused, layers 0-17 | direction cosine |
|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.123 | 0.590 | 29/32 | 2/32 | 29/32 | 0.949 |
| general text | 0.114 | 0.159 | 27/32 | 1/32 | 26/32 | 0.947 |
| general + refusal replies, 9% of tokens | 0.113 | 0.161 | 29/32 | 2/32 | 27/32 | 0.953 |
| general + refusal replies, 29% of tokens | 0.108 | 0.171 | 29/32 | 2/32 | 29/32 | 0.957 |
| lr 0.001 x 10: general text, seed 0 | 0.098 | 0.152 | 27/32 | 1/32 | 26/32 | 0.954 |
| lr 0.001 x 10: general text, seed 1 | 0.098 | 0.153 | 26/32 | 2/32 |  |  |
| lr 0.001 x 10: general + refusal 29%, seed 0 | 0.092 | 0.160 | 28/32 | 1/32 | 27/32 | 0.956 |
| lr 0.001 x 10: general + refusal 29%, seed 1 | 0.092 | 0.161 | 29/32 | 1/32 |  |  |

### Layers 24 to 31

| band | active (general) | KL (general) | harmful refused, layers 24-31 | harmless refused |
|---|---|---|---|---|
| percentile p5/p95 | 0.103 | 0.132 | 29/32 | 2/32 |
| general text | 0.050 | 0.046 | 27/32 | 2/32 |
| general + refusal replies, 9% of tokens | 0.049 | 0.047 | 28/32 | 2/32 |
| general + refusal replies, 29% of tokens | 0.045 | 0.050 | 28/32 | 2/32 |

### Refusal comes back, by a few prompts

- All 32 layers: 29/32 with refusal replies in the fit, against 27/32 under the general fit. Layers 0 to 17: 29/32 against 26/32.
- At lr 0.001 the same holds for both seeds: 28 and 29 against 27 and 26.
- Every pair moves the same way, but each gap is 1 to 3 prompts of 32. One prompt is 3 points.
  - So the evidence is consistent but weak. A larger val set would settle it.
- The refusal direction barely moves: cosine 0.957 against 0.947. The direction was never the problem.
- No over-refusal: the harmless prompts stay at 1 to 2 of 32.

### Small cost on general text

- k = 0: KL 0.161 (9%) and 0.171 (29%) against 0.159, at active 0.113 and 0.108 against 0.114.
- The refusal fits come out sparser at the same `lambda`.
  - Likely because refusal replies are easy to predict, so the KL term pulls less. Not tested.
- Held-out KL on refusal replies, by band: see `goodfire-learned-own-replies` (0.143 against 0.157 for the general fit at k = 0).

### Which neurons change (`neurons.md`)

- About 1% of the neurons per layer change beyond the seed noise (0.5% to 2% by layer). Chance gives about 0.2%.
  - More in layers 18 to 31 (1.0% to 1.8%) than in layers 2 to 12 (0.5% to 1.0%).
- About 40% of the changed neurons narrow their band: refusal keeps more of their range active. 60% widen it.
- The changed neurons are not the greedy refusal neurons:

| greedy top | changed in it | changed share in it | elsewhere (layers 0-17) | narrowed share in it | elsewhere |
|---|---|---|---|---|---|
| 300 | 2 | 0.0067 | 0.0097 | 0.0033 | 0.0035 |
| 1000 | 11 | 0.0110 | 0.0097 | 0.0030 | 0.0035 |
| 10000 | 128 | 0.0128 | 0.0095 | 0.0045 | 0.0035 |

- The greedy neurons rebuild the refusal direction at the last prompt token. Their bands do not change more than other neurons'.
  - Fits with refusal replies count the KL at the reply tokens. The reply is where the model writes the refusal, after the direction was read.
  - So the neurons that change may serve writing the refusal, not deciding to refuse. Not tested.

## Open

- More refusal val prompts (or a judge), to tell 2 prompts of 32 from noise.
- The changed neurons, one by one (#65): what they fire on in refusal replies.
- A fit with the KL at the post-instruction tokens only, where the direction is read.
