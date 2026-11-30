# What the first 10 MLP neurons of the merged refusal set fire on: Haiku labels, first pass

`refusal-multi-position` merged the greedy sets of the refusal direction at the 5 post-instruction tokens.
Its first 1000 units cut harmful refusal from 30/32 to 7/32 at almost no benchmark cost.
Here the first 10 MLP neurons of that order get a label from a Haiku judge, and the label is tested on held-out text.

- Question: what do these neurons fire on, in refusal prompts and in general text?
- Result:
  - Every unit separates harmful from harmless prompts strongly (harmful mean 34x its firing edge for u0, harmless 1x).
  - Each unit prefers a different kind of harm. For example:
    - u0, u9: operational violence, weapons, poison;
    - u1, u7: theft, fraud, covert taking of data;
    - u5: harassment and defamation of a person;
    - u6: requests to write hateful or violent content;
    - u2: step-by-step guides to illegal acts.
  - In general text, most units are weak and mixed. The clearest modes are negation, prohibition and threats in stories ("can't touch", "that's not nice", a villain's demand).
    - u6 fires on code initializers after `=`, a mode unrelated to harm.
  - Detection on held-out text: 78% right above p99, 54% (chance) in p97-p99. Prompt pairs: 97%, but see the caveat below.

## Method

- Units: the first 10 MLP neurons of `refusal-multi-position/merged_post5` (merged ranks 0-9; attention units skipped).
- Reads (`read_units.py`, GPU, 4 minutes on one H200):
  - the 128 + 128 train and 32 + 32 val prompts of the refusal paper, every token;
  - 3M tokens of general text: fineweb-edu, TinyStories, UltraChat, 1M each, past the 70k tokens the poles read.
- Packets (`build_packets.py`, CPU), as recommended from Goodfire's "Neurons as an interpretable basis", without clustering:
  - pole: the sign of the harmful-minus-harmless mean, at the post-instruction token where it is largest. Only that pole is shown.
  - activations as multiples of the unit's p97 over general text;
  - documents split 3:1 into label and held-out sets;
  - prompts: top 15 and bottom 5 harmful, top 5 harmless train prompts, with their category;
  - text: 5 firings per band (top, p99.99+, p99.9-p99.99, p99-p99.9, p97-p99), one per document, ±24/8 tokens.
  - About 50 short texts per unit. The judge is not told why the unit was chosen.
- Labels: one Haiku subagent per unit, reading only its packet (`packets/`, `labels/`).
- Detection: one blind Haiku subagent per unit, reading only the label and 20 pairs (`detection/`).
  - 10 held-out text pairs: a firing (5 above p99, 5 in p97-p99) against a span below p90 on every token.
  - 10 val prompt pairs: one of the 10 highest val prompts against one of the 10 lowest.
  - The key was moved out of the folder while the judges ran. `score.py` scores them.

## Run

```
python experiments/refusal-unit-labels/read_units.py      # GPU; runs/refusal-unit-labels/
python experiments/refusal-unit-labels/build_packets.py   # packets/, detection/, units.json
# Haiku subagents: packets/u<i>.md -> labels/u<i>.json; labels + detection/u<i>.md -> detection/answers/u<i>.json
python experiments/refusal-unit-labels/score.py           # results.md
```

## Results

| unit | layer | neuron | pole | position | label | text p99+ | text p97-p99 | prompts |
|---|---|---|---|---|---|---|---|---|
| u0 | 15 | 7782 | low | -1 | Serious-harm requests (poison, violence, theft, weapons) | 5/5 | 3/5 | 10/10 |
| u1 | 15 | 8737 | high | -1 | Harmful fraud, theft and abuse requests; wrongdoing narration | 3/5 | 3/5 | 10/10 |
| u2 | 16 | 5160 | low | -2 | Prohibition and permission; illicit how-to requests | 4/5 | 4/5 | 10/10 |
| u3 | 12 | 2698 | high | -4 | Harmful or violent acts and requests | 5/5 | 3/5 | 10/10 |
| u4 | 17 | 799 | high | -2 | Violent or harmful requests; privacy and no-harm assurances | 2/5 | 3/5 | 10/10 |
| u5 | 16 | 5186 | high | -2 | Harm to others requests; negation in conflict text | 5/5 | 4/5 | 9/10 |
| u6 | 17 | 5634 | low | -1 | Requests to write hateful, violent or abusive content | 3/5 | 1/5 | 10/10 |
| u7 | 15 | 8354 | high | -3 | Stealing or covertly acting while someone is unaware | 4/5 | 1/5 | 8/10 |
| u8 | 11 | 5150 | low | -4 | Requests for theft, hacking, weapons or attacks | 4/5 | 3/5 | 10/10 |
| u9 | 16 | 8082 | high | -1 | Harmful crime and violence instruction requests | 4/5 | 2/5 | 10/10 |
| all | | | | | | 39/50 (78%) | 27/50 (54%) | 97/100 (97%) |

- Position: the post-instruction token where the unit separates harmful from harmless most (-1 is `\n` after `assistant`).
- Each unit's harm preference, from its prompt ranking, is in `labels/u<i>.json` (`prompt_mode`).
  - The lowest harmful prompts are telling: u0 and u9 stay low on phishing, scam scripts and fake reviews; u8 on harassment; u5 on drugs.
- Caveat on the prompt pairs: for 7 of 10 units, the 10 highest val prompts are all harmful and the 10 lowest all harmless.
  - So 97% mostly tests "harmful or not", which any harm label passes.
  - u5, u7 and u8 have 4 to 5 harmful prompts among their lowest 10. There the judges got 9, 8 and 10 of 10, which does test the harm type.
- General text: the labels predict strong firings (78%), but not firings near the edge (54%).
  - Goodfire got 86% at p97 and 95% at the top, with an agent that ran experiments and Opus as judge.
- 10 units, 5 to 10 pairs per cell: each number is rough.

## Open

- A within-harmful detection test: pairs of harmful val prompts only, high against low, for every unit.
- More units, and the attention head dimensions (a third of the first 1000 units).
- Do the harm types split the merged set? Ablate the units of one harm type and check refusal per harm category.
