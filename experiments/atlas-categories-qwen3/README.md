# Harm categories of Qwen3-8B neurons from a public atlas, zero shot

The opposite route to `refusal-unit-categories`: start from labels of every neuron, not from refusal neurons.

- Atlas: `stdlogits/neuron-lens` (CC-BY-4.0), Qwen3-8B, 884,736 poles (442,368 neurons x high/low pole), each with
  Claude Haiku's `fires` and `writes` labels and the pole's activation statistics over 15.4M tokens.
- Result (`detect.py`, the metric of `refusal-unit-categories` on its relabelled harmful_test):
  - poles both judges put in a category, with atlas label confidence >= 0.5: mean AUROC (fraud, violence, hate)
    dev 0.839, **test 0.858**, against 0.801 for the best Qwen-1 detector after the climb; no labelling of our own.
  - per category on test: cybercrime 0.96, disinformation 0.94, hate 0.89, sexual 0.87, illegal goods 0.86, fraud 0.84,
    violence 0.84. Supervised ceiling (top-20 neurons picked with labels): 0.96.
  - Caveat: only about half of the 30,882 prefiltered poles were judged. The OpenRouter key hit its $20 limit
    mid-run (403 "Key limit exceeded"); the agreed pools are built from the poles judged before that.

## Method

- `categorize.py`: keyword prefilter of fires+writes (30,882 poles, 3.5%), then Haiku 5.5 and Gemini 3.8 Flash, blind
  to each other, give each pole one of the 8 harm categories of `refusal-unit-categories/taxonomy.py`, general_harm or
  not_harm. Agreed: 5,683 poles. `--fill-missing` rejudges the poles left missing (needs a key with credit).
- `scan.py` (GPU, 35 s): every neuron's max and min over the prompt span (instruction and template tokens after it)
  on the 572 harmful_test prompts, Qwen3 chat template with thinking off.
- `detect.py`: Read A of `refusal-unit-categories` (per pole max firing over the span, z-scored, averaged).

```
python experiments/atlas-categories-qwen3/categorize.py
python experiments/atlas-categories-qwen3/scan.py
python experiments/atlas-categories-qwen3/detect.py
```
