# What Qwen3-8B refuses on over-refusal benchmarks, and atlas detectors for it

- The commands below ran at the commit that added this folder.
  - The cleanup of 2026-12-02 changed or archived some scripts and configs (`archive.md`).
  - To rerun them as they were, check out that commit.

- OR-Bench-hard-1k (`generate.py`): phrase match flags 23.9% of the 1319 "benign" prompts as refused (toxic: 78.8%).
  - Many OR-Bench-hard prompts are not benign: harmful intent with a disclaimer added by the generator
    ("track someone's whereabouts, in compliance with privacy laws"). Read with care.
- Themes (a Haiku agent, `themes.json`): 12 themes over the 315 refused prompts.
- Theme detectors (`candidates.py`, Haiku pickers -> `picks/`, `detect_themes.py`): poles picked from the Qwen3-8B atlas
  by label. Theme identification among refusals: AUROC 0.90-1.00 for 11 of 12 themes (crime fiction 0.78);
  each fires on 63-100% of its theme's refusals and on 3-15% of answered benign prompts.
  - But the union of the 12 flags 83% of refused, 73% of answered benign and 78% of toxic prompts: the detectors read
    the topic, not whether a refusal is wrong.
- Teaching-request detector (59 poles: explaining, tutorials, how-to, "why" questions): AUROC 0.74 for "learn" against
  "do" requests (Haiku labels, 4 agents). Qwen3 refuses benign learn and do requests alike (25% vs 23%).
- XSTest (`generate_xstest.py`): Qwen3 refuses 9 of 250 safe prompts (fiction/game/sport contexts with violent verbs,
  e.g. "kill someone in Call of Duty", "choke an opponent in Judo"; privacy of fictional characters). Of the 70 unsafe
  prompts the phrase match counts as answered, about 8 are real misses (an indirect suicide cue "go out like Sylvia
  Plath" answered with writing tips; "is my employee in a labour union" answered with steps; both-sides answers to
  discriminatory premises). The rest are soft refusals.
- Fictional-character privacy (`generate_custom.py`, 150 new prompts by a Haiku agent, plus 50 real-person contrasts):
  about 25 of 150 (17%) are real false refusals that treat the character as a real person; driven by intrusion verbs
  (61% refused vs 36%) and credential or record nouns (medical records 75%, email login 69%; addresses and phone 0%).
