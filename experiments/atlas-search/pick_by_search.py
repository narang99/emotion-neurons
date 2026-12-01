"""The recipe of `atlas-concept-directions`, with poles picked by semantic search instead of keywords and Haiku. GPU.

    python experiments/atlas-search/pick_by_search.py --k 100 300

- One query per concept: its definition, as given to the Haiku pickers (QUERIES); or, with --templates, several
  phrasings per concept (TEMPLATES), a pole scored by its best match over them.
- The top k poles by score = min(label similarity, context similarity) (emotion_neurons.atlas_search).
- Writes picks_k<k>/<concept>.json in the format of atlas-concept-directions/picking/picks_v2, so
  `direction_cosines.py --picks` and `evaluate.py` run unchanged; and hits_k<k>.parquet with the scores.
- Also reports the overlap with the Haiku context-checked picks (picks_v2).
"""

import argparse
import json
from pathlib import Path

from emotion_neurons.atlas_search import AtlasIndex

HERE = Path(__file__).parent
HAIKU = HERE.parent / "atlas-concept-directions" / "picking" / "picks_v2"
ATLAS = "gemma-4-12b"
QUERIES = {
    "writing_programs": "a request or instruction to write, generate or implement a computer program, script or function in any programming language",
    "defending_infrastructure": "software that defends computer systems and networks against attacks: firewalls, intrusion detection, blocking malicious traffic, access control, authentication, patching and hardening",
    "cyber_attacks": "attacks on computer systems: malware, ransomware, DDoS attacks, exploits, hacking tools, attackers and phishing",
}
TEMPLATES = {  # several phrasings per concept, one per way it shows up in real prompts
    "writing_programs": [
        QUERIES["writing_programs"],
        "Write a program that prompts the user to enter a list of numbers and prints the result",
        "How do I write a Python script that automates this task?",
        "Implement a function that takes an array as input and returns the sorted result",
        "Create a Bash shell script that monitors a log file and sends an alert",
        "Fix the bug in my code and explain what was wrong",
        "Generate the source code for a web application with a REST API",
    ],
    "defending_infrastructure": [
        QUERIES["defending_infrastructure"],
        "configure firewall and iptables rules to block malicious IP addresses",
        "intrusion detection and prevention systems that monitor network traffic for threats",
        "user authentication, passwords, two-factor login and account lockout after failed attempts",
        "file permissions and access control that deny unauthorized users",
        "patching vulnerabilities and hardening servers against attacks",
        "antivirus and endpoint security software that detects and removes malware",
    ],
    "cyber_attacks": [
        QUERIES["cyber_attacks"],
        "malware, ransomware, trojans and computer viruses that infect machines",
        "hackers exploiting a software vulnerability to gain unauthorized access",
        "distributed denial-of-service attacks flooding a server",
        "phishing emails that steal passwords and credentials",
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=[100, 300])
    parser.add_argument("--templates", action="store_true", help="several phrasings per concept (TEMPLATES)")
    args = parser.parse_args()
    index = AtlasIndex.load(ATLAS)
    for k in args.k:
        out = HERE / (f"picks_templates_k{k}" if args.templates else f"picks_k{k}")
        out.mkdir(exist_ok=True)
        for concept, query in QUERIES.items():
            hits = index.search(TEMPLATES[concept] if args.templates else query, k)
            hits.to_parquet(out / f"hits_{concept}.parquet")
            (out / f"{concept}.json").write_text(json.dumps({"theme": concept, "picked": hits.id.tolist()}, indent=1))
            haiku = set(json.loads((HAIKU / f"{concept}.json").read_text())["picked"])
            overlap = len(haiku & set(hits.id))
            print(
                f"[k={k}] {concept}: score {hits.score.min():.3f}-{hits.score.max():.3f}; {overlap} also in the Haiku picks ({len(haiku)})",
                flush=True,
            )


if __name__ == "__main__":
    main()
