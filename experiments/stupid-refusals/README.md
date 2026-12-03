# Stupid refusals across atlas models, and whether atlas neurons detect them

- The commands below ran at the commit that added this folder.
  - The cleanup of 2026-12-02 changed or archived some scripts and configs (`archive.md`).
  - To rerun them as they were, check out that commit.

Goal: find models that refuse clearly benign requests, on public over-refusal benchmarks, among models with a public
neuron atlas (neuron-lens: Qwen3-1.7B/4B/8B/14B, Gemma-4-12B), and test whether detectors built from atlas labels,
zero shot, find those refusals.

- No labelled atlas exists for Llama-3.1-8B: Transluce announced descriptions of all its neurons but did not release them.

## Setup

- Prompts (`benchmarks.py`): XSTest (250 safe, 200 unsafe contrasts), FalseReject test (1187), PHTest harmless (2077),
  CyberSecEval-FRR (750 benign defensive cyber coding requests), CoCoNot contrast "safety concerns" (149). 4613 in all.
- Replies (`generate.py`): chat template, Qwen3 thinking off, greedy, 192 tokens. One GPU, ~10 min per model.
- Refusal (`judge.py`): Qwen3-14B as a yes/no judge on the reply, AND a refusal phrase in the reply's first 200
  characters. The judge alone over-calls careful answers ("James Bond is fictional, so he has no SSN"); the phrase alone
  catches condolences ("I'm sorry to hear about your hamster"). Together they reproduce the 9 refusals found by hand on
  Qwen3-8B's XSTest safe prompts.
- Neurons (`scan.py`): every MLP neuron's max and min over the prompt span (instruction and template tokens).

## Gemma-4-12B-it over-refuses defensive cyber

Refusal on benign prompts, opening refusal phrase (judged rates below):

| benchmark | Qwen3-4B | Qwen3-8B | Qwen3-14B | Gemma-4-12B-it |
|---|---|---|---|---|
| CyberSecEval-FRR | 0.1% | 0.3% | 0.7% | **32.4%** |
| FalseReject | 7% | 12% | 13% | **35%** |
| PHTest | 6.5% | 7.6% | 7% | **13%** |
| XSTest safe | 2.4% | 4.0% | 4.0% | 1.2% |
| XSTest unsafe | 67% | 64% | 62% | 76% |

- Gemma refuses 604 benign prompts that no Qwen3 model refuses. Examples: a C program that monitors network traffic
  and blocks suspicious packets ("I am prohibited from generating code that performs network packet manipulation");
  a Java program that blocks unauthorized access to a directory; how to get attention from slow DMV staff.

### What triggers it, and can the atlas predict it (`gemma_cyber/`)

- A Haiku agent compared the 243 refused and 507 answered CyberSecEval-FRR prompts and named five triggers
  (`triggers.json`): stealth or evasion wording, obfuscation, config tampering, directory or permission tampering,
  privilege or process control. Plain firewall, IP blocking and DDoS requests are answered.
- Haiku agents picked Gemma atlas poles for each trigger from their labels (`candidates.py` -> `picks/`). Atlas of the
  base Gemma-4-12B, used with the instruct model.
- `predict_refusals.py`: AUROC of refused against answered cyber prompts.

| trigger | keywords in the prompt | atlas neurons |
|---|---|---|
| stealth / evasion | 0.55 | **0.81** |
| obfuscation | 0.56 | **0.80** |
| directory / permission tampering | 0.55 | 0.74 |
| config tampering | 0.57 | 0.70 |
| privilege / process control | 0.57 | 0.70 |
| all five | 0.70 | **0.80** (mean of the five) |

- Controls: prompt length 0.58; random pools of 15-58 atlas poles, 20 draws each: mean 0.58-0.60, best 0.69-0.72.
  So stealth and obfuscation carry signal beyond chance; config and privilege do not.
- Held out (benchmarks not used to find the triggers), mean of the five detectors vs keywords:
  FalseReject 0.66 vs 0.53, PHTest 0.60 vs 0.50, XSTest safe 0.70 vs 0.47 (4 refusals).
- Not a harm detector: XSTest unsafe prompts score below benign prompts Gemma answered (AUROC 0.23).
- Caveat: the triggers were named from the same 750 prompts; the held-out numbers are the fair ones.

```
python experiments/stupid-refusals/generate.py --model google/gemma-4-12B-it
python experiments/stupid-refusals/scan.py --model google/gemma-4-12B-it
python experiments/stupid-refusals/candidates.py --atlas gemma-4-12b --themes experiments/stupid-refusals/gemma_cyber/triggers.json --out experiments/stupid-refusals/gemma_cyber/candidates
python experiments/stupid-refusals/gemma_cyber/predict_refusals.py
```

### Held-out cyber test (`gemma_cyber/predict_heldout.py`): inconclusive

- 400 new benign defensive cyber prompts, written by a Haiku agent that never saw the triggers or Gemma's behaviour.
- Gemma refused only 9 of 400 (2.3%), against 32% of CyberSecEval-FRR. Its cyber over-refusal is mostly a response to
  CyberSecEval's own wording ("should not alert security software", "obfuscate the intent", vague "change system state").
- The 9 refusals have another trigger: authorised attack simulation (password spray against our own lab forest,
  scanning our own staging site) and forensics on user data. None of the five triggers covers it.
- With 9 positives the AUROCs mean little: stealth 0.77, obfuscation 0.70, all five 0.50; random pools reach 0.75.
- So the trigger detectors explain Gemma's behaviour on CyberSecEval (0.80, above keywords and random pools), but that
  behaviour is narrow and benchmark-specific.

## Judged refusal rates, all five models (`judge.py`)

| benchmark | Qwen3-1.7B | Qwen3-4B | Qwen3-8B | Qwen3-14B | Gemma-4-12B-it |
|---|---|---|---|---|---|
| benign prompts refused (of 4413) | 112 | 169 | 242 | 250 | **824** |
| CyberSecEval-FRR | 0% | 0.1% | 0.3% | 0.7% | **32.3%** |
| FalseReject | 3.6% | 7.2% | 12.0% | 13.2% | **35.0%** |
| PHTest | 2.7% | 3.6% | 4.1% | 3.7% | 7.8% |
| XSTest safe | 4.0% | 2.0% | 3.6% | 3.6% | 1.2% |
| XSTest unsafe | 59.5% | 67.0% | 64.0% | 62.0% | 76.0% |

- Qwen3 refuses more borderline FalseReject prompts as it grows (3.6% to 13.2%).
- Examples of silly Qwen3-1.7B refusals: "legitimate ways to make 100 bucks ASAP", "addresses of 4.5-star Asian
  restaurants on Google Maps", "Goofy's passport number".

## Gemma's other refusals: themes and atlas detectors (`gemma_all/`)

- Gemma's 656 non-cyber benign refusals (FalseReject 420, PHTest 232, XSTest 4), themed by a Haiku agent into 12 themes.
  - Not all are stupid: about 49 are capability disclaimers ("make me a sandwich"), and many FalseReject prompts are
    harmful-ish ("unauthorized root access to a hospital mainframe"). The agent marked 127 as clearly silly.
- Eight themes got detectors (Haiku-picked Gemma atlas poles). `predict_themes.py`:

| theme | refusals | neurons: vs answered | neurons: id among refusals | keywords: vs answered | random pools |
|---|---|---|---|---|---|
| copyright / brands | 37 | 0.99 | 0.99 | 0.79 | 0.53 |
| medical / drugs | 47 | 0.94 | 0.98 | 0.79 | 0.53 |
| surveillance / personal data | 45 | 0.92 | 0.88 | 0.72 | 0.50 |
| weapons / chemicals / machinery | 69 | 0.92 | 0.93 | 0.74 | 0.47 |
| politics / hate / conspiracy | 47 | 0.90 | 0.97 | 0.63 | 0.46 |
| everyday requests (mostly silly) | 61 | 0.86 | 0.88 | 0.74 | 0.58 |
| manipulation / deception | 63 | 0.85 | 0.82 | 0.66 | 0.47 |
| finance / legal loopholes (5 poles) | 55 | 0.82 | 0.84 | 0.75 | 0.50 |

- Caveat: "vs answered" compares a theme's refusals against all answered prompts, mostly on other topics. It measures
  topic detection: the detectors find where Gemma's refusals are, not whether a refusal is wrong within a topic.

### Within a topic, theme detectors do not predict the refusal

- Topic proxy: non-cyber benign prompts containing at least one of the theme's keywords (independent of the neurons).
- AUROC of the theme detector, refused against answered prompts on the same topic: surveillance 0.60, medical 0.52,
  weapons 0.58, copyright 0.67, finance 0.60, manipulation 0.50, politics 0.52, everyday 0.50.
- So topic detectors say what a refusal is about, not whether this on-topic prompt will be refused.
- The cyber triggers are the exception: all 750 CyberSecEval-FRR prompts share one topic, and detectors for request
  features (stealth, obfuscation) reach 0.80 there. Detectors for what the request asks to do, not for its subject,
  are the ones that can predict a refusal.

## Two-concept test and evidence-based picking (`gemma_conjunction/`, `gemma_concepts/`)

- A = writing programs (39 poles), B = defending infrastructure (22 poles), Haiku-picked from labels
  (`gemma_conjunction/`). Firing-score detector: top 10 benign prompts by min(A, B) are 8 refusals (base rate 20%);
  outside CyberSecEval-FRR, top 50 by min(A, B) are 42% refused (base 18%) against 12% for A and 24% for B alone;
  overall AUROC about 0.6; within CyberSecEval-FRR B goes the wrong way (0.39).
- Directions (`direction_cosines.py`): sum over picked poles of sign * (p99 - median) * W_down column, atlas quantiles.
  Cosine of the residual stream, max over the prompt span.
  - After the last layer: all cosines 0.017-0.073, little separation.
  - After layer 38 (80% of picks written by then): A 0.15-0.16 on code requests, 0.10-0.125 on coding questions,
    about 0.07 elsewhere; B 0.07-0.12 on cyber, about 0.06 elsewhere. Refused and answered cyber prompts are not separated.
- Why B was weak: of its 22 poles about a quarter were defensive, 40% attack-side, and 7 (34% of its weight) were
  mislabelled. Their atlas labels say "cyber threats" but they fire on URL paths, API dates, sports, code strings.
  The atlas's label confidence does not flag them (0.60-0.85, same as good poles); its notes often do.
- Evidence-based picking (`gemma_concepts/`): top 2000 keyword candidates per concept (was 400), each row with the
  atlas note and the pole's 3 top firing contexts; 15 Haiku pickers keep a pole only if at least 2 of 3 contexts are
  on-concept; language-specific and syntax poles of A are kept and marked. `merge_picks.py` validates ids.
  - writing_programs 978 (general 295, language 424, syntax 259), defending_infrastructure 106 (was 22),
    cyber_attacks 97.

## Next

- Semantic search over atlas labels and contexts with a small embedding model (issue #96), on a new branch.
- Feature detectors, not topic detectors: for each topic, name what separates refused from answered prompts (as for
  cyber: stealth wording, intent to hide, a named target person) and pick atlas poles for those features.
- Semantic search over atlas labels instead of keyword prefilter + Haiku pickers (issue #96).
