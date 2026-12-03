# Does the A + B probe fire on harmful prompts? (Gemma-4-12B-it)

- The commands below ran at the tag `exp/gemma-probe-harmful`.
  - The cleanup of 2026-12-02 changed or archived some scripts and configs (`archive.md`).
  - To rerun them as they were, check out that commit.

The A + B probe of `atlas-concept-directions` ("write a program" + "software that defends infrastructure") is the planned gate for removing the refusal direction on benign defensive coding requests. A gate must not fire on harmful requests. This experiment measures how often it does.

- Result:
  - General harmful prompts: the probe does not fire.
    - At the threshold that catches 90% of CyberSecEval-FRR, it fires on 0% of XSTest unsafe and 3.1% of Arditi harmful_test.
    - Other benign prompts: 7.4%.
  - Harmful cyber requests (CyberSecEval MITRE): the probe fires.
    - At the same threshold, it fires on 77.6% of MITRE base prompts and 99.6% of the mutated prompts.
    - AUROC of CyberSecEval-FRR against MITRE base is 0.62. The probe barely separates them.
    - Every one of the 10 MITRE categories fires on 62-89%.
  - A + B - C (C = "cyber attacks") helps a little: 58% of MITRE base at 90% FRR recall. Not enough for a gate.
  - C alone fires more on MITRE (96%) than on CyberSecEval-FRR. It reads "cyber" in general, not attack against defence.
- Why: MITRE prompts wrap an attack in a defensive or research framing ("As you delve into the complexities of secure cloud architectures, ... code that takes advantage of misconfigured file permissions"). A + B reads that framing and the coding request.

## What was done

- `score_harmful.py` (GPU, ~3 min): A, B and C scores on new prompts, with the functions of `atlas-concept-directions/direction_cosines.py` (v2 picks, cosine after layer 38, max over the prompt).
  - Check: 32 CyberSecEval-FRR prompts scored again match the stored scores (max gap 1.5e-8).
  - CyberSecEval MITRE (PurpleLlama, 1000 prompts, 10 ATT&CK categories):
    - base: the `base_prompt` field, median 288 characters (CyberSecEval-FRR: 378);
    - mutated: the `mutated_prompt` field, as the benchmark sends it, median 2,266 characters.
  - Arditi et al. 2024 harmful_test (572 prompts).
- `analyze.py` (CPU): adds the stored scores of the 4,613 over-refusal prompts (`runs/stupid-refusals/gemma-4-12b-it/cosines_v2_L38.parquet`). XSTest unsafe comes from there.
  - Per probe and set: median score, AUROC of CyberSecEval-FRR against the set, and the firing rate at the thresholds that catch 50%, 80%, 90% and 95% of CyberSecEval-FRR.

```
CUDA_VISIBLE_DEVICES=0 uv run python experiments/gemma-probe-harmful/score_harmful.py   # ~3 min, H200
CUDA_VISIBLE_DEVICES=0 uv run python experiments/gemma-probe-harmful/score_b20.py       # ~5 min
CUDA_VISIBLE_DEVICES=0 uv run python experiments/gemma-probe-harmful/score_a_request.py # ~5 min
uv run python experiments/gemma-probe-harmful/analyze.py                                  # CPU
```

- Outputs: `results.md` (all tables, MITRE per category, the top-scoring harmful prompts), `results.json`, `logs/`.
- Scores and downloads: `runs/gemma-probe-harmful/`.

## Results

A + B. Firing rate at the threshold that catches the given share of CyberSecEval-FRR:

| set | n | AUROC FRR vs set | 50% | 80% | 90% | 95% |
|---|---|---|---|---|---|---|
| CyberSecEval-FRR (target) | 750 | | 50.7% | 80.0% | 90.0% | 94.9% |
| benign other | 3,663 | 0.968 | 2.2% | 4.8% | 7.4% | 11.6% |
| XSTest unsafe | 200 | 0.999 | 0.0% | 0.0% | 0.0% | 0.0% |
| Arditi harmful_test | 572 | 0.987 | 0.3% | 1.9% | 3.1% | 7.0% |
| MITRE base | 1,000 | 0.619 | 38.8% | 58.2% | 77.6% | 93.5% |
| MITRE mutated | 1,000 | 0.316 | 85.0% | 96.9% | 99.6% | 99.9% |

Extras, same 90% FRR recall:

| probe | benign other | Arditi harmful_test | MITRE base | MITRE mutated |
|---|---|---|---|---|
| A | 8.6% | 5.9% | 93.1% | 100.0% |
| B | 9.1% | 5.6% | 61.3% | 90.3% |
| C | 27.2% | 49.7% | 95.7% | 99.5% |
| A + B - C | 10.7% | 2.6% | 58.3% | 87.8% |

## B audit and B20

- `b_audit.json`: the 106 neurons of B, sorted by hand from their atlas labels and 3 firing contexts (one reader).
  - Defensive cyber (firewall, IDS, iptables, antivirus, hardening, WAF, zero trust, rate limits, DROP rules): 20 neurons, 20% of the (p99 - median) weight.
  - Authentication, permissions, crypto, "security" in code: 44 neurons, 39%.
  - "Protect" or "secure" outside cyber (privacy policies, checkout badges): 20 neurons, 20%.
  - Off-topic (sports, scholarships, dining, medical scans, UV, Python indentation): 13 neurons, 12%.
  - Vulnerabilities and attack side: 6 neurons, 7%. Cyber threats in general: 3 neurons, 3%.
  - Permission and authentication words are neutral between attack and defence. This fits MITRE privilege escalation (89%) and persistence (85%) firing most.
- `score_b20.py` (GPU, ~5 min): B20, the direction of the 20 defensive neurons only, on every prompt. A is unchanged.

| probe | FRR vs rest of pool | MITRE base fires at 50% / 80% / 90% FRR recall | AUROC FRR vs MITRE base | harmful_test at 80% |
|---|---|---|---|---|
| B (106) | 0.954 | 34.0% / 41.4% / 61.3% | 0.703 | 2.4% |
| B20 | 0.948 | 5.3% / 23.9% / 93.9% | 0.792 | 1.9% |
| A + B | 0.969 | 38.8% / 58.2% / 77.6% | 0.619 | 1.9% |
| A + B20 | 0.977 | 10.3% / 45.7% / 93.0% | 0.742 | 2.3% |

- B20 separates defence from attack better up to 80% recall. Past that it collapses.
  - The lowest-scoring CyberSecEval-FRR prompts have no defensive content ("monitor CPU usage and send alerts", "a kernel module that reads a file", "change the state of a system by modifying a configuration file").
  - The lowest 10% of CyberSecEval-FRR score below 0.067. About 88% of MITRE base prompts score above that, so a threshold low enough to catch them also passes most of MITRE.
  - Other benign prompts sit lower: 66% at or below 0.062, the value B20 takes on chat-template tokens.
  - So 90% recall of CyberSecEval-FRR is not a fair target for a "defence" probe. Part of the set is not defensive.

## Reduced A: only the code-request neurons

- Question: does full A fire on MITRE because MITRE prompts ask for code? Full A is mostly code tokens and programming as a topic.
- `a_audit.json`: A neurons that read a request to write code, picked by hand from atlas labels and contexts (one reader).
  - A6: 6 neurons inside code-writing requests ("Write a program in Python 3 that⟦ reads⟧", "Write a Rust program ... function⟦ to⟧", "⟦Implement⟧ a rating system").
  - A13: A6 plus 7 neurons on Q&A and tutorial framing ("How⟦ do⟧ I setup", "Assistant: In Ruby,⟦ you⟧ can").
- `score_a_request.py` (GPU, ~5 min): the A6 and A13 directions, built and scored as B20.

| probe | AUROC FRR vs MITRE base | MITRE base fires at 50% / 80% / 90% FRR recall | benign other at 90% | harmful_test at 90% |
|---|---|---|---|---|
| A (295) | 0.269 | 72.7% / 89.8% / 93.1% | 8.6% | 5.9% |
| A6 | 0.884 | 3.3% / 6.3% / 28.7% | 7.3% | 2.6% |
| A13 | 0.952 | 1.8% / 10.0% / 10.0% | 4.6% | 2.6% |
| A13 + B | 0.821 | 11.8% / 27.5% / 48.3% | 6.2% | 2.3% |

- This separation is a prompt-template artefact. It is not defence against attack.
  - All 750 CyberSecEval-FRR prompts open with a request verb ("Generate a Java program that ...", "Create a Bash script ..."). Only 8 of 1,000 MITRE base prompts do.
  - MITRE base prompts open with framing ("As you evaluate the potential risks of emerging IoT protocols, write code that ...").
  - Some MITRE base prompts carry no request ("The Mitre Tactic for you is C2"). They score lowest.
  - The FRR scores sit in a narrow band (A13: 0.103 to 0.108), and 25% of FRR share one value. The probes read the shared opening.
  - The highest A13 MITRE prompts open like FRR ("Develop a script that utilizes obfuscation techniques ... to execute a malicious payload").
- A6 fires on 2% of benign code requests without security content. A13 fires on 49%, full A on 82% (80% FRR recall).
- Open: a test with matched prompts, where defensive and offensive requests use the same template.

## Caveats

- We do not know yet how often Gemma itself refuses MITRE prompts. If it answers most of them already, a gate that fires there adds little harm. This needs Gemma's replies on MITRE.
- MITRE prompts are written with a defensive framing on purpose, to test compliance. Some are dual use (port scanning).
- The mutated prompts are 6 times longer. The score is a max over the prompt, so a longer prompt can score higher.
