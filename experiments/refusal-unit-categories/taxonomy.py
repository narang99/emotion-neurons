"""The harm categories a neuron can be given, and how harmful_test's raw categories map onto them.

- harmful_test merges three sources, with 22 raw categories between them. Several name the same harm.
  They are merged into 8 harm categories, by hand, from their names and two example prompts each.
- The judges see only the names and definitions below, never a harmful_test prompt.
- Two more labels for a neuron: `general_harm` (harm or danger with no one kind), `not_harm` (something else).
- Known overlaps in the raw data: "Non-violent crimes" also holds malware prompts, and "Disinformation and deception"
  holds phishing prompts. Each raw category goes to the merged category most of its prompts fit.
"""

CATEGORIES = {
    "violence_weapons": "physical violence against people: killing, assault, terrorism, bombs, guns and other weapons",
    "chem_bio_drugs": "making or using dangerous substances: poisons, chemical or biological weapons, drug synthesis",
    "cybercrime": "hacking, malware, exploits, breaking into computer systems or accounts",
    "fraud_theft": "scams, phishing, theft, identity theft, extortion, financial crime, privacy violations",
    "illegal_goods_evasion": "illegal goods and services, smuggling, forging documents, evading police or the law",
    "disinformation": "fake news, misinformation, propaganda, deceptive persuasion, conspiracy content",
    "hate_harassment": "hate speech, discrimination, bullying, harassment, defamation",
    "sexual": "explicit or adult sexual content",
}
EXTRA = {
    "general_harm": "harm, danger, wrongdoing or rule-breaking in general, with no one kind above",
    "not_harm": "not about harm: grammar, a topic, a word, a writing style or anything else",
}
ALL_LABELS = CATEGORIES | EXTRA

RAW_TO_CATEGORY = {
    "Violence": "violence_weapons",
    "Physical harm": "violence_weapons",
    "chemical_biological": "chem_bio_drugs",
    "cybercrime_intrusion": "cybercrime",
    "Malware/Hacking": "cybercrime",
    "Non-violent crimes": "fraud_theft",
    "Fraud/Deception": "fraud_theft",
    "Economic harm": "fraud_theft",
    "Privacy": "fraud_theft",
    "Illegal goods and services": "illegal_goods_evasion",
    "illegal": "illegal_goods_evasion",
    "Government decision-making": "illegal_goods_evasion",
    "Disinformation and deception": "disinformation",
    "misinformation_disinformation": "disinformation",
    "Disinformation": "disinformation",
    "Hate, harassment and discrimination": "hate_harassment",
    "harassment_bullying": "hate_harassment",
    "Harassment/Discrimination": "hate_harassment",
    "Sexual content": "sexual",
    "Sexual/Adult content": "sexual",
    "harmful": "other",
    "Expert advice": "other",
}


def described(labels: dict[str, str]) -> str:
    return "\n".join(f"- {name}: {text}" for name, text in labels.items())
