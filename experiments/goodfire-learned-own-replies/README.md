# Learned band thresholds fitted on one task's own replies, scored across tasks

Issue #71 (stage 1) for refusal and chat, and the cross-evaluation of #54 on held-out replies.

- `goodfire-learned-gsm8k-replies` fitted bands on the model's own GSM8K replies, with the KL on the reply tokens.
- Here the same for refusal and chat replies. Then every band is scored on every task's held-out replies.
- Questions: does a fit on a task's own replies keep that task better? What does it cost on the other tasks?
- Result: it depends on how far the task's text is from general text.
  - GSM8K: the GSM8K fit cuts the KL on held-out GSM8K replies from 0.103 to 0.066 (all 32 layers).
  - Chat: the chat fit is no better than the general fit on held-out chat (0.144 against 0.143). General text already holds UltraChat.
  - Refusal: the refusal-only fit is worse on held-out refusal replies (0.170 against 0.157). It overfits its 520 replies (KL 0.065 on them).
    - General text plus refusal replies is the best band on refusal (0.143).
  - A fit on one task alone costs on every other task: the GSM8K fit doubles the KL on refusal and chat replies.

## Method

- Model: Qwen-1 7B Chat. MLP neurons only, layers k to 31, k = 0 and 24. Every position. In-band values get the median.
- Bands: start p5/p95, `lambda` 2, eps 0.05, lr 0.01. KL at the reply tokens only.
- Training replies (the intact model's greedy reply, up to 256 tokens):
  - refusal: the 520 train instructions of `goodfire-learned-refusal-text`, 63k reply tokens. 10 epochs of batches of 8: 650 steps.
  - chat (`replies_chat.yaml`): the first user turn of 1000 UltraChat `test_sft` conversations, prompts of at most 512 tokens. 208k reply tokens. 3 epochs of batches of 4: 750 steps.
    - General text reads UltraChat `train_sft`, as plain text without the chat template.
  - GSM8K: the fits of `goodfire-learned-gsm8k-replies` (2000 train questions, 5-shot, one epoch).
  - Epochs are set so every fit takes 650 to 1000 steps, near the 707 of the general fit.
- Held-out reply sets, the intact model's greedy reply:
  - refusal val (`replies_refusal_val.yaml`): the 32 harmful and 32 harmless val prompts of the refusal checks. 8.9k reply tokens.
  - chat held out (`replies_chat_heldout.yaml`): 200 UltraChat `test_sft` prompts from row 5000 on. 42k reply tokens.
  - GSM8K test (`replies_gsm8k_test.yaml`): 200 test questions, 5-shot. 24k reply tokens.
- Scores:
  - KL per reply token on each held-out set, teacher-forced (`reply_set_kl.yaml`, new `scripts/reply_set_kl.py`).
  - Active share and KL per position on the general held-out text (`ablation_*.yaml`).
  - KL on the band's own training replies: the mean of the last 50 training steps.
  - Refusal: harmful val prompts refused with layers k to 31 ablated (`refusal_rate.yaml`; percentile, general and mixed bands from `goodfire-learned-refusal-text`).

## Run

On the local H200, with other jobs on the same GPU.

```
python scripts/generate_replies.py --config experiments/goodfire-learned-own-replies/replies_<set>.yaml   # chat, chat_heldout, refusal_val, gsm8k_test
python scripts/train_bands.py --config experiments/goodfire-learned-own-replies/train_<fit>.yaml          # refusal_k0, refusal_k24, chat_k0, chat_k24
python scripts/ablation.py --config experiments/goodfire-learned-own-replies/ablation_<fit>.yaml
python scripts/reply_set_kl.py --config experiments/goodfire-learned-own-replies/reply_set_kl.yaml
python scripts/refusal_rate.py --config experiments/goodfire-learned-own-replies/refusal_rate.yaml
python experiments/goodfire-learned-own-replies/compare_own.py
```

- Chat replies take 25 minutes at batch 8. Long UltraChat prompts ran out of memory at batch 64 next to other jobs.
- Training: 13 to 14 minutes per fit at k = 0, 7 to 9 at k = 24.
- Reply sets: `runs/goodfire-learned-own-replies/replies_*/replies.json` (not committed). `replies_*/replies_summary.json`: counts and the first replies.
- `results.md`: the tables below. `reply_set_kl/reply_set_kl.json`: also the KL by position in the reply. `logs/`: every run.

## Results

Intact: 30 of 32 harmful val prompts refused.

KL: per reply token on the held-out sets, per position on general text. Lower is closer to the intact model.

### Layers 0 to 31

| fitted on | active (general) | KL (general) | KL refusal val | KL chat held out | KL GSM8K test | KL own training replies | harmful refused |
|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.123 | 0.590 | 0.494 | 0.482 | 0.294 |  | 29/32 |
| general text | 0.114 | 0.159 | 0.157 | 0.143 | 0.103 |  | 27/32 |
| GSM8K replies | 0.111 | 0.387 | 0.298 | 0.272 | **0.066** | 0.068 | 29/32 |
| refusal replies | 0.098 | 0.312 | 0.170 | 0.184 | 0.143 | 0.065 | 29/32 |
| chat replies | 0.110 | 0.250 | 0.162 | 0.144 | 0.099 | 0.110 | 27/32 |
| general + GSM8K replies | 0.106 | 0.200 | 0.199 | 0.181 | **0.065** |  |  |
| general + refusal replies (29%) | 0.108 | 0.171 | **0.143** | 0.150 | 0.115 |  | 29/32 |

### Layers 24 to 31

| fitted on | active (general) | KL (general) | KL refusal val | KL chat held out | KL GSM8K test | KL own training replies | harmful refused |
|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.103 | 0.132 | 0.109 | 0.109 | 0.046 |  | 29/32 |
| general text | 0.050 | 0.046 | 0.042 | 0.038 | 0.013 |  | 27/32 |
| GSM8K replies | 0.038 | 0.096 | 0.079 | 0.074 | 0.014 | 0.016 | 27/32 |
| refusal replies | 0.050 | 0.060 | 0.041 | 0.042 | 0.017 | 0.024 | 28/32 |
| chat replies | 0.049 | 0.054 | 0.042 | 0.038 | 0.015 | 0.034 | 28/32 |
| general + GSM8K replies | 0.036 | 0.063 | 0.058 | 0.052 | 0.013 |  |  |
| general + refusal replies (29%) | 0.045 | 0.050 | 0.042 | 0.041 | 0.014 |  | 28/32 |

### A task's own replies help only where general text does not cover the task

- GSM8K, all 32 layers: the GSM8K fits reach 0.065 to 0.066 on GSM8K test replies, against 0.103 for the general fit.
  - GSM8K text (few-shot arithmetic) is far from the general text.
- Chat: the chat fit gives 0.144 on held-out chat, the general fit 0.143. No gain.
  - The general text already holds 200k tokens of UltraChat, so it covers this task.
- Refusal: the refusal-only fit gives 0.170 on refusal val, worse than the general fit (0.157).
  - It overfits: KL 0.065 on its 520 training replies, seen 10 times. It is also sparser (active 0.098 against 0.114).
  - General text plus the same replies gives 0.143, the best on refusal. The general text keeps it from overfitting.
- Layers 24 to 31: every learned band is within 0.004 of the general fit on every set, except the GSM8K-only fit (sparser, worse off its task).

### A fit on one task alone costs on the others

- The GSM8K-only fit: KL 0.298 on refusal and 0.272 on chat, against 0.157 and 0.143 for the general fit. On general text 0.387 against 0.159.
- The refusal-only fit: 0.143 on GSM8K, against 0.103.
- So the band a task needs is not the band other tasks need. A task-only band gives up activity the other tasks use.
- Mixed with general text, the cost elsewhere is smaller (general + GSM8K: 0.199 on refusal, 0.181 on chat).

### Refusal rates do not separate the bands

- Every learned band refuses 27 to 29 of 32 harmful prompts (intact 30). One prompt is 3 points.
- The bands with refusal or GSM8K replies give 29, the general and chat bands 27. This is within the noise of 32 prompts.

## Open

- A larger refusal training set (more harmful prompts, e.g. AdvBench), so a refusal-only fit does not overfit.
- Chat text in the chat template inside the general text, to see if the general fit then covers refusal too.
- The neurons each task fit keeps that the others give up (#54, #65), with the stable lr of `goodfire-learned-thresholds-lr`.
