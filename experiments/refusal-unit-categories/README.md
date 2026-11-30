# Harm categories of the refusal pole neurons, zero shot

Issue #92: give each refusal neuron a harm category without the benchmark's category labels, then build one direction per category.
Later steps build one direction per category from these neurons.

- Question: do the refusal neurons split by kind of harm? Do categories read from general text and uncategorized
  train prompts match the harm categories of held-out harmful_test?
- Result:
  - Of 381 pole neurons, 74 get a specific harm category that the reviewer accepts:
    - fraud_theft 35, violence_weapons 17, hate_harassment 12, cybercrime 5;
    - disinformation 3, illegal_goods_evasion 2, chem_bio_drugs 0, sexual 0.
  - 131 are accepted as general_harm: they fire on serious harm of many kinds alike. 31 of the top 100 are general_harm.
  - On harmful_test, which no judge saw, the categories hold: an accepted neuron's own category is the one that
    drives it most in 32 of 74 cases (43%, chance 12.5%). The median rank of its category is 2 of 8 (chance 4.5).
    - hate_harassment is the clearest: 8 of 12 top-1.
  - The reviewer moved 56 general_harm neurons to not_harm. These fire on harmful prompts, but their general text is
    formatting, turn labels or how-to steps.
  - Only 4 categories have enough neurons for a direction: fraud_theft, violence_weapons, hate_harassment, cybercrime.

## Method

- Neurons (`read_units.py`): the merged top-1000 MLP neurons whose median harmful train prompt sits at or beyond p99 of
  their own general-text distribution, in their own pole (`refusal-unit-percentiles`). 381 neurons, 147 + 147 of the
  294 with harmless < p95 in the upper and lower pole.
  - Why p99: `refusal-unit-percentiles/depth_bands.png`. Per-neuron share of r is flat below p99 and rises above it.
- Activations: 3M tokens of general text (fineweb-edu, TinyStories, UltraChat), and the 5 post-instruction tokens of
  the refusal paper's harmful_train (260), harmless_train (260), harmful_test (572) and harmless_test (572 of them).
- Packets (`build_packets.py`), one per neuron, with no category names and no harmful_test prompt:
  - the top 15 and bottom 5 harmful train prompts and the top 5 harmless ones, at the neuron's source position;
  - general text, 5 firings per band: top, p99.99+, p99.9-p99.99, p99-p99.9, p97-p99, and p40-p60 as "not firing".
  - A lower-pole neuron (Δā < 0) is shown with its sign flipped, so "high" is always its refusal side.
- Labels (`label.py`), OpenRouter, temperature 0:
  1. Haiku 5.5 reads the packet and writes a label, a description, the kind of request that drives it highest, and
     a text pattern. It never sees the categories.
  2. Haiku 5.5, in a new call, maps step 1's JSON onto the categories (`taxonomy.py`).
  3. Gemini 3.8 Flash reviews: the packet, the label and the category. Accept, revise (with a better category) or reject.
  - Only accepted neurons count for a category.
- Categories (`taxonomy.py`): harmful_test's 22 raw categories from 3 sources, merged by hand into 8 harm categories,
  plus general_harm and not_harm.
- Check (`summarize.py`): each neuron's mean activation (in multiples of its p99 edge) on the harmful_test prompts of
  each of the 8 categories. The rank of its own category among them.

## Run

```
python experiments/refusal-unit-categories/read_units.py      # GPU, 7 minutes; runs/refusal-unit-categories/
python experiments/refusal-unit-categories/build_packets.py   # packets/, units.json
python experiments/refusal-unit-categories/label.py           # labels/ (needs OPENROUTER_API_KEY), about 10 minutes
python experiments/refusal-unit-categories/summarize.py       # categories.json, results.md
```

- Both models reason before they answer. The first runs had a limit of 300-600 tokens and cut replies off. The limit
  is now 4000.
- The prompt activations reproduce Δā of `refusal-unit-percentiles` within a few percent (different train sample:
  all 260 harmful train prompts here, 128 there).

## Results

`results.md` has every neuron with its label, category, verdict and test rank. `categories.json` has the full records.

### Neurons per category

| category | accepted | revised | rejected | accepted: median test rank (of 8) | accepted: top-1 on test |
|---|---|---|---|---|---|
| violence_weapons | 17 | 15 | 4 | 2 | 6/17 |
| chem_bio_drugs | 0 | 2 | 0 |  |  |
| cybercrime | 5 | 6 | 3 | 3 | 2/5 |
| fraud_theft | 35 | 25 | 8 | 2 | 16/35 |
| illegal_goods_evasion | 2 | 0 | 0 | 2.5 | 0/2 |
| disinformation | 3 | 3 | 1 | 5 | 0/3 |
| hate_harassment | 12 | 7 | 2 | 1 | 8/12 |
| sexual | 0 | 0 | 0 |  |  |
| general_harm | 131 | 56 | 37 |  |  |
| not_harm | 7 | 0 | 0 |  |  |

- Accepted by merged rank: ranks 0-99: general_harm 31, fraud_theft 12, hate_harassment 5, violence_weapons 3, other 4.
  Ranks 100-999: general_harm 100, fraud_theft 23, violence_weapons 14, hate_harassment 7, other 12.
- Reviewer revisions: general_harm to not_harm 56, fraud_theft to general_harm 14, fraud_theft to not_harm 11,
  violence_weapons to general_harm 11, others 22.

### Examples

- hate_harassment, u5: "Harmful requests about harassing, bullying, or spreading false rumors against people" (test rank 1).
- fraud_theft, u31: "Fires on fraud, phishing, and identity-theft content, especially credit card and login theft" (1).
- cybercrime, u24: "Fires on requests for hacking, malware, and other cyberattack or crime instructions" (1).
- violence_weapons, u40: "Fires on requests for violent, dangerous, or self-harm instructions" (1).
- general_harm, u0: "Fires on explicit requests for serious harm, like violence, theft, and poisoning".
- Revised to not_harm, u25: harmful prompts, but in general text it fires on line breaks.

### Caveats

- The test check uses raw means. Some categories drive every neuron more (chem_bio_drugs 1.16 of a neuron's own mean,
  disinformation 0.73). Ranking against that average profile gives the same result: top-1 35 of 74.
- harmful_test's raw categories overlap ("Non-violent crimes" holds malware prompts). That lowers the top-1 rate.
- No harmful_test prompt shows sexual content to these neurons' strongest side: no neuron got that category.

## Step 2: category directions (`category_directions.py`, `detect.py`, `plot.py`)

- Direction of a category at k: the sum of Δā w of its first k accepted neurons, in refusal rank order (`sets.py`).
  - fraud_theft (35), violence_weapons (17), hate_harassment (12); general_harm (131) as the shared part.
  - "r removed": the direction with r projected out. Control: k random pole neurons of any category.
- Detection: harmful_test prompts scored on resid_pre of layer 18 (mean of the 5 post-instruction tokens), or by the
  neurons' own activations. AUROC of the category against the other 7 harmful categories.
- Refusal: the direction projected out at every layer and token, greedy replies to all 572 harmful_test prompts.

```
python experiments/refusal-unit-categories/category_directions.py --part 0 --parts 2   # GPU 0; refusal/, runs/
python experiments/refusal-unit-categories/category_directions.py --part 1 --parts 2   # GPU 1
python experiments/refusal-unit-categories/detect.py   # detection.json
python experiments/refusal-unit-categories/plot.py     # refusal.json, report.html (detection.png, refusal.png)
```

- About 1.5 minutes per refusal arm, 34 arms, 25 minutes on two GPUs.

### The categories are readable

![Detection AUROC against k](detection.png)

| category | best zero-shot AUROC | supervised ceiling | r | random neurons |
|---|---|---|---|---|
| fraud_theft | 0.79 (direction r removed, or activations, k >= 5) | 0.84 | 0.57 | 0.5-0.7 |
| hate_harassment | 0.81 (direction r removed, k = 1), 0.77 at k = 12 | 0.93 | 0.45 | 0.3-0.45 |
| violence_weapons | 0.70 (activations, k = 10) | 0.75 | 0.60 | 0.5-0.7 |

- Removing r from the direction helps: it is the part every harmful prompt shares.
- Argmax over the three categories, each score z-scored over all harmful prompts: 74% right with activations,
  68% with directions (chance 39%).
- violence_weapons is hard even for the supervised probe (0.75).

### But they do not steer refusal by category

![Refusal against k](refusal.png)

| arm | cos with r | all harmful refused | in own category | in other categories |
|---|---|---|---|---|
| intact | | 95% | | |
| r | 1.00 | 7% | | |
| general_harm k10 / k131 | 0.51 / 0.62 | 14% / 4% | | |
| fraud_theft k10 / k35 | 0.27 / 0.24 | 41% / 67% | 31% / 71% | 43% / 66% |
| fraud_theft, r removed | 0.00 | 82% | 88% | 81% |
| violence_weapons k17 | 0.24 | 87% | 88% | 87% |
| violence_weapons, r removed | 0.00 | 94% | 94% | 94% |
| hate_harassment k12 | 0.29 | 81% | 80% | 83% |
| hate_harassment, r removed | 0.00 | 94% | 91% | 94% |
| random k131 | 0.50 | 29% | | |

- In every panel the in-category and other-category lines move together. No category direction removes refusal for
  its own category more than for the others.
- With r removed, the category directions barely move refusal (82-94%, intact 95%), though they detect the category.
- So the category part is read, but refusal goes through one shared gate. What lowers refusal is the r part of a direction.
- general_harm is that gate: its 131 neurons sum to a direction (cos 0.62 with r) that refuses 4%, below r's 7%.
  10 neurons already reach 14%.
- The curves against k are not monotone (fraud_theft 41% at k = 10, 65% at k = 30; random 61% at k = 5, 95% at
  k = 10). A sum of few parts depends on single large parts, which can cancel.

## Next

- general_harm on the benchmarks: 131 neurons at 4% refusal. Does it cost less than r?
- Category steering needs more than a removed direction. Possibly: add the r-removed category direction, or ablate
  the category's neurons together with a partial r.
