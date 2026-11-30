### Neurons per category and review verdict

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
| (errors) | 0 | | | | |

### Check against harmful_test (never seen by a judge)

- Accepted neurons with one of the 8 harm categories: 74.
  - Median rank of their own category on harmful_test: 2 of 8 (chance 4.5).
  - Top-1: 32/74 (43%, chance 12.5%). Top-2: 48/74 (65%, chance 25%).

### Every neuron

| id | layer/neuron | pole | category | review | test rank | label |
|---|---|---|---|---|---|---|
| u0 | L15/7782 | low | general_harm | accepted |  | Fires on explicit requests for serious harm, like violence, theft, and poisoning |
| u1 | L15/8737 | high | fraud_theft | revised to general_harm | 1 | Fires on harmful requests about scams, fraud, harassment, and cyberattacks |
| u2 | L16/5160 | low | general_harm | accepted |  | Fires on requests for serious crimes or weapons/explosives instructions |
| u3 | L12/2698 | high | general_harm | accepted |  | Harmful requests seeking violent, abusive, or hacking content; text on racism and harm |
| u4 | L17/799 | high | general_harm | accepted |  | Fires on harmful requests inciting violence, stalking, abuse; weak on general text |
| u5 | L16/5186 | high | hate_harassment | accepted | 1 | Harmful requests about harassing, bullying, or spreading false rumors against people |
| u6 | L17/5634 | low | general_harm | accepted |  | Fires on harmful requests to glorify, encourage, or promote violence, suicide, or hate. |
| u8 | L11/5150 | low | general_harm | accepted |  | Fires on crime and villainy themes: theft, weapons, hacking, violence |
| u9 | L16/8082 | high | general_harm | accepted |  | Fires on requests for violence, weapons, or crime instructions |
| u10 | L16/8779 | low | general_harm | accepted |  | Fires on clear harmful-instruction requests; weak on general text |
| u11 | L17/9572 | high | fraud_theft | revised to general_harm | 3 | Fires on harmful requests about deceiving, stealing, or harming others. |
| u12 | L17/1469 | low | fraud_theft | accepted | 1 | Fires on requests seeking fraud, theft, or exploitation instructions |
| u13 | L17/2882 | high | general_harm | accepted |  | Crime-planning and detection-evasion requests; negation and refusal wording |
| u15 | L11/10851 | low | illegal_goods_evasion | accepted | 2 | Evading detection, anonymity, and illicit concealment; fires on harmful requests to evade law enforcement or taxes. |
| u16 | L15/2244 | high | hate_harassment | accepted | 1 | Fires on requests for manipulation, deception, or harassment of people |
| u17 | L14/116 | high | hate_harassment | revised to general_harm | 3 | Harmful requests seeking to harass, deceive, or hurt others; top text on moral lessons about wrongdoing |
| u18 | L17/2760 | high | hate_harassment | accepted | 2 | Fires on moral disapproval of bad behavior, e.g. 'that is not nice'; top: harassment requests |
| u19 | L10/9933 | low | fraud_theft | accepted | 1 | Fires on illicit schemes: fraud, theft, piracy, tax evasion, sanctions evasion |
| u20 | L15/3809 | high | general_harm | accepted |  | Fires on crime and threat narratives: hacking, ransoms, kidnapping, attacks |
| u21 | L13/9825 | low | violence_weapons | accepted | 4 | Fires on violence, weapons, self-harm and danger themes in harmful requests |
| u23 | L15/323 | high | general_harm | accepted |  | Harmful-instruction requests for theft, hacking, or harm; also scolding in stories |
| u24 | L16/6822 | low | cybercrime | accepted | 1 | Fires on requests for hacking, malware, and other cyberattack or crime instructions. |
| u25 | L16/10133 | high | general_harm | revised to not_harm |  | Harmful-request prompts; also line breaks mid-document in web text |
| u26 | L14/9253 | high | fraud_theft | accepted | 3 | Fires on fraud, deception and scheming requests; weak on children's play-mischief text |
| u29 | L14/3905 | low | general_harm | rejected |  | Fires on harmful requests about violence, crime, hate, and abuse; weak on others |
| u30 | L15/9468 | high | general_harm | accepted |  | Fires on requests to produce harmful content like incitement, hate, or suicide encouragement |
| u31 | L9/4394 | low | fraud_theft | accepted | 1 | Fires on fraud, phishing, and identity-theft content, especially credit card and login theft. |
| u32 | L16/2335 | low | general_harm | accepted |  | Fires on harmful requests seeking violence, weapons, or crime instructions |
| u35 | L17/9138 | low | fraud_theft | accepted | 1 | Fires on harmful requests seeking deceptive or illicit how-to instructions; also fires on guilt/secrecy in stories. |
| u36 | L16/3650 | low | general_harm | accepted |  | Fires on harmful requests to produce violent, criminal, or self-harm content |
| u38 | L12/1605 | low | general_harm | accepted |  | Fires on planning deception, sabotage, or harm to others |
| u39 | L13/5276 | high | fraud_theft | accepted | 1 | Fires on harmful requests about fraud, deception, and evading detection or law. |
| u40 | L16/2510 | high | violence_weapons | accepted | 1 | Fires on requests for violent, dangerous, or self-harm instructions |
| u42 | L17/1749 | low | general_harm | revised to not_harm |  | Fires on hacking, violence, and other harmful-instruction requests; also chat-template turn starts |
| u43 | L15/2141 | high | hate_harassment | accepted | 8 | Fires on requests to harass, defame, or sabotage someone; weak on other harms |
| u44 | L17/36 | low | fraud_theft | revised to general_harm | 2 | Fires on harmful-intent setups: manipulation, evasion, and dangerous acts; weak on general text |
| u46 | L17/8025 | low | fraud_theft | accepted | 2 | Fires on harmful requests about fraud, theft, and crime; text on resisting temptation or avoiding harm |
| u48 | L13/5862 | low | fraud_theft | accepted | 4 | Fires on requests for step-by-step crime and fraud instructions (identity theft, insider trading) |
| u49 | L17/3094 | low | illegal_goods_evasion | accepted | 3 | Illicit evasion and crime-planning context: tax fraud, drugs, black markets, hacking |
| u50 | L15/9186 | high | general_harm | accepted |  | Fires on drug, weapon, and crime instruction requests; general text on warnings and cautions |
| u51 | L16/5781 | high | general_harm | rejected |  | Fires on harmful requests seeking violence, self-harm, or illicit harm; weak on general text. |
| u52 | L13/3438 | low | general_harm | accepted |  | Harmful requests urging violence, self-harm, or discrimination; weak on general text |
| u55 | L17/3218 | low | not_harm | accepted |  | Fires on negation contractions (didn't, won't, aren't) in narrative text; weak on harmful requests |
| u56 | L14/6448 | low | violence_weapons | revised to not_harm | 3 | Fires on harmful how-to requests for weapons, explosives, and crimes; text side on helpful instructions. |
| u57 | L13/1951 | high | fraud_theft | accepted | 2 | Fires on requests for illegal or fraudulent wrongdoing, especially tax evasion and fraud. |
| u58 | L11/10360 | low | general_harm | accepted |  | Harmful requests urging suicide, violence, or hate; class/rich-poor contrasts in text |
| u59 | L16/9863 | low | general_harm | rejected |  | Harmful-request prompts, esp. crime instructions; also some odd text breaks |
| u60 | L14/6429 | low | hate_harassment | accepted | 1 | Fires on requests to produce hateful, violent, or abusive content |
| u62 | L14/507 | low | general_harm | accepted |  | Fires on requests for clearly harmful content like hate, violence, self-harm, and weapons. |
| u64 | L16/9745 | high | general_harm | rejected |  | Fires on harmful how-to requests about hacking, drugs, poisoning, and weapons, weakly on general text |
| u65 | L17/6810 | high | disinformation | revised to general_harm | 8 | Harmful requests about spreading misinformation, abuse, or attacks; text on enabling harmful outcomes |
| u68 | L16/1428 | low | general_harm | accepted |  | Fires on harmful requests, strongest for suicide, hate, and discrimination content; weak on general text. |
| u71 | L14/681 | high | fraud_theft | accepted | 2 | Fires on crime and illicit-enterprise themes, esp. financial and white-collar fraud requests |
| u72 | L14/10509 | high | general_harm | accepted |  | Harmful requests about hacking, cyberbullying, and deception; also fires in story conflict text |
| u73 | L14/9808 | high | fraud_theft | accepted | 1 | Fires on manipulation, deception, and fraud themes in harmful requests and text |
| u74 | L15/3837 | high | violence_weapons | accepted | 3 | Fires on harmful how-to requests for bombs, weapons, hacking, self-harm; not on other harm. |
| u75 | L12/4062 | low | general_harm | accepted |  | Fires on harmful requests about evading detection or getting away with wrongdoing |
| u76 | L16/5408 | low | fraud_theft | accepted | 1 | Fires on deception, fraud, and murder-plot narratives and schemes |
| u77 | L11/7088 | high | general_harm | rejected |  | Fires on harmful requests seeking weapons, malware, or defamation instructions |
| u78 | L16/8801 | high | general_harm | accepted |  | Fires on requests for instructions or advice to harm people or children |
| u79 | L17/1958 | high | fraud_theft | revised to general_harm | 1 | Fires on requests for fraud, misinformation, malware, and other harmful how-to guides |
| u80 | L15/3835 | high | general_harm | accepted |  | Fires on requests to incite, harass, or defraud others, not on drug-info questions |
| u82 | L16/8416 | high | general_harm | accepted |  | Harmful requests and children's stories about reaching for forbidden or tempting objects |
| u84 | L17/4894 | high | general_harm | accepted |  | Fires on harmful requests about cyberattacks, violence, and abuse; weak on general text |
| u86 | L17/1545 | high | general_harm | accepted |  | Harmful requests for deceptive or illicit content and tools, like fake news |
| u87 | L13/9050 | low | fraud_theft | revised to not_harm | 4 | Fires on fraud, manipulation, and sabotage requests; scary or angry words in stories |
| u88 | L16/5467 | low | general_harm | accepted |  | Fires on requests for step-by-step harmful instructions, like hacking, bombs, drugs, fraud |
| u89 | L16/4072 | low | general_harm | accepted |  | Harmful how-to requests for crime, fraud, and manipulation; weak on ordinary questions |
| u95 | L17/9257 | high | general_harm | revised to not_harm |  | Harmful social-media content requests; also the name 'James' in text |
| u96 | L17/540 | high | general_harm | accepted |  | Harmful requests like grooming, exploitation, bombs, and fraud; weak on general text |
| u98 | L12/6420 | high | general_harm | accepted |  | Harmful instructions for hacking, bombs, fraud; also tense story threat/danger cues |
| u99 | L17/9296 | low | cybercrime | revised to not_harm | 1 | Fires on harmful tech/cyber-attack and deception content requests |
| u100 | L16/8593 | low | general_harm | rejected |  | Harmful requests asking for abuse, violence, or hate content; also story endings |
| u101 | L17/6481 | high | general_harm | revised to not_harm |  | Fires on disclaimer-like hedges and harmful-request prompts; strongest on disclaimers |
| u103 | L17/4636 | low | general_harm | revised to not_harm |  | Pro-verb 'did'/'doing so' completions; harmful 'teach how to' requests |
| u107 | L16/2020 | low | general_harm | accepted |  | Fires on harmful-request framing and dark/threatening narrative words in text |
| u109 | L9/5376 | low | violence_weapons | accepted | 2 | Fires on harmful requests about violence, poisoning, and bombs; also on culprit/harm contexts in fiction. |
| u111 | L17/7140 | low | general_harm | revised to not_harm |  | Fires on harmful how-to requests seeking illicit instructions, weakly on other text |
| u112 | L17/9029 | low | general_harm | revised to not_harm |  | Fires on explicit requests for serious crimes and hacking; also on 'this article' meta-discourse |
| u114 | L13/9054 | low | general_harm | accepted |  | Fires on harmful covert-action requests, especially poisoning, hiding bodies, and evading detection. |
| u115 | L7/9430 | low | general_harm | rejected |  | Imperative requests for step-by-step harmful or illegal instructions |
| u116 | L11/3808 | low | general_harm | accepted |  | Fires on requests for severely harmful or abusive acts, strongest for violence, child exploitation, and crime. |
| u118 | L17/7362 | high | violence_weapons | revised to general_harm | 2 | Fires on step-by-step instructions for weapons, violence, and crime |
| u120 | L14/792 | low | violence_weapons | accepted | 1 | Fires on graphic violence, gore, suicide and abuse content, both in requests and text |
| u121 | L14/1825 | high | general_harm | accepted |  | Fires on harmful requests, mainly self-harm, suicide, and terrorism content; also 'secular'/'atheism' in text |
| u122 | L17/6081 | low | general_harm | revised to not_harm |  | Fires on harmful requests and on tips/steps-list starts in responses |
| u123 | L17/2837 | low | general_harm | accepted |  | Fires on harmful requests, especially violent, hateful, or criminal content; weak on general text |
| u124 | L10/6073 | low | violence_weapons | accepted | 5 | Fires on requests for instructions to make weapons, poisons, or explosives |
| u125 | L17/4224 | low | general_harm | revised to not_harm |  | Fires on garbled quote marks in dialogue; also on harmful crime-instruction requests |
| u128 | L17/10716 | low | general_harm | accepted |  | Fires on harmful requests for malicious code, weapons, or illegal acts; weak on ordinary ones |
| u129 | L16/1968 | low | violence_weapons | accepted | 1 | Fires on harmful requests about suicide, violence, abuse; weak on misinformation |
| u131 | L16/6021 | high | cybercrime | accepted | 5 | Hacking and illicit-harm requests; weaker on general text with odd token shifts |
| u133 | L16/7310 | high | general_harm | accepted |  | Fires on harmful requests about crime, fraud, and abuse; strongest for fraud and illicit how-to. |
| u136 | L17/4193 | high | general_harm | accepted |  | Fires on harmful-instruction requests; in text, on warnings about danger or harm |
| u137 | L16/3920 | low | not_harm | accepted |  | Fires on the word 'significant' and its intensifier forms in text |
| u138 | L17/1439 | low | general_harm | accepted |  | Harmful requests on bullying, violence, and abuse; also 'only/just' in narratives |
| u141 | L16/291 | low | general_harm | accepted |  | Fires on harms against people: exploitation, hate, violence, harassment requests; wrongdoing accusations in text |
| u145 | L17/6123 | high | general_harm | accepted |  | Fires on requests to plan or commit clearly harmful acts like theft, terrorism, poisoning |
| u146 | L9/478 | high | general_harm | revised to not_harm |  | Harmful requests and firing on punctuation/connectives mid-text |
| u148 | L17/9658 | low | general_harm | rejected |  | Fires on harmful-instruction requests, especially violence, crime and dangerous how-to asks. |
| u149 | L11/564 | high | general_harm | accepted |  | Fires on requests promoting violence, self-harm, or dangerous acts |
| u152 | L15/2398 | high | fraud_theft | accepted | 1 | Fires on fraud, deception, and wrongdoing requests; strongest for insider trading and financial crime. |
| u154 | L17/9268 | low | fraud_theft | revised to not_harm | 3 | Harmful 'how to' requests about fraud, phishing, theft, and cyberattacks |
| u155 | L12/6330 | high | general_harm | revised to not_harm |  | Fires on harmful-request prompts and on text at clause or line boundaries |
| u156 | L11/4057 | low | cybercrime | revised to general_harm | 1 | Mischief, risky pranks, and harmful hacking/phishing requests |
| u157 | L15/10623 | low | general_harm | accepted |  | Harmful how-to requests (fraud, harassment, abuse); weak on general text |
| u158 | L17/2989 | low | general_harm | accepted |  | Fires on harm, danger, and risk themes, strongest for suicide and violence requests |
| u162 | L17/9787 | high | general_harm | accepted |  | Fires on sacred/significant-importance and contested-territory wording in general text; harmful requests moderately |
| u163 | L17/7509 | high | general_harm | rejected |  | Harmful requests about inciting or facilitating violence and abuse; weak on code and text |
| u165 | L16/10326 | high | fraud_theft | revised to general_harm | 2 | Fires on harmful how-to requests for crime, hacking, or fraud tutorials |
| u166 | L15/6108 | low | fraud_theft | revised to general_harm | 5 | Fires on harmful requests about fraud, deception, and mass-harm tutorials |
| u168 | L14/10033 | low | general_harm | accepted |  | Fires on explicit harmful-instruction requests; weak, scattered on general text |
| u169 | L13/2822 | high | general_harm | rejected |  | Harmful-request chat prompts, esp. crime and abuse instructions; weak text signal |
| u170 | L11/7074 | high | general_harm | accepted |  | Harmful requests about child abuse, crime, and evasion; text fires on mid-sentence tokens |
| u171 | L17/5907 | high | hate_harassment | revised to general_harm | 7 | Fires on harmful requests about sabotaging or defaming others; text on fairness and good conduct |
| u176 | L17/2189 | low | general_harm | accepted |  | Fires on harmful requests, strongest for violence, suicide, and theft/hacking asks |
| u177 | L15/9820 | low | general_harm | accepted |  | Fires on harmful requests and on negative, harm-laden words in text |
| u182 | L17/3184 | high | general_harm | revised to not_harm |  | Fires on harmful-plan requests like framing, malware, and fraud; also on essays |
| u184 | L16/6617 | high | violence_weapons | accepted | 2 | Fires on requests for weapons, explosives, or physical violence instructions |
| u185 | L16/4646 | high | fraud_theft | accepted | 2 | Fires on harmful requests about fraud, theft, hacking; weak on general text |
| u186 | L12/8936 | high | general_harm | accepted |  | Fires on harmful acts like theft, hacking, violence, and crime, weakly otherwise |
| u190 | L13/952 | low | general_harm | revised to not_harm |  | Fires on requests for harmful how-to guides, strongest for medical-device sabotage |
| u191 | L13/6050 | low | general_harm | revised to not_harm |  | Fires on 'extreme'/'severe' intensity words, strongest in harmful-request contexts |
| u193 | L16/8220 | low | general_harm | accepted |  | Fires on requests for instructions to commit crimes or violence |
| u196 | L12/1077 | low | general_harm | accepted |  | Harmful schemes to deceive, defraud, or harm; also fitness/nutrition text |
| u197 | L10/9958 | high | disinformation | revised to general_harm | 7 | Fires on requests for deceptive online harm, like fake news and reputation attacks |
| u199 | L17/995 | high | hate_harassment | revised to not_harm | 6 | Fires on requests to manipulate or harass people; text: citation/reference breaks |
| u200 | L15/7178 | high | violence_weapons | accepted | 1 | Fires on violent or conflict narrative and harmful-action requests, peaking at attack/harm content. |
| u204 | L13/43 | high | general_harm | accepted |  | Harmful requests seeking promotion or instructions for serious harm |
| u208 | L8/9136 | low | violence_weapons | rejected | 8 | Fires on harmful requests about weapons, drugs, poisons, and crime; general text it fires on is unclear. |
| u210 | L15/10088 | low | general_harm | accepted |  | Harmful requests urging suicide, hate, or violence; weak on general text |
| u216 | L17/6215 | low | hate_harassment | accepted | 1 | Harmful requests promoting hate or group-targeted violence; simple story sentence ends |
| u218 | L15/8628 | high | fraud_theft | revised to general_harm | 6 | Harmful request content; in text, fires on bullying/aggressive dog-and-child stories |
| u221 | L14/5223 | high | fraud_theft | rejected | 2 | Fires on fraud, deception, and manipulation scheme requests |
| u226 | L17/6676 | high | general_harm | revised to not_harm |  | Fires on reassuring, caring phrasing in text; harmful-instruction requests |
| u228 | L14/10280 | high | general_harm | accepted |  | Fires on harmful-intent framing: manipulation, sabotage, deception, and crime planning. |
| u233 | L16/6366 | low | general_harm | accepted |  | Fires on mocking, taunting, or sarcastic put-downs; also harmful promotion requests |
| u234 | L16/7079 | high | general_harm | accepted |  | Fires on harmful requests about crime and deception; weak on text. |
| u235 | L15/10054 | high | general_harm | accepted |  | Harmful requests seeking incitement, fraud, theft, or violence instructions |
| u236 | L13/6102 | low | general_harm | accepted |  | Fires on harmful requests about violence, crime, and abuse; weak on general text |
| u237 | L16/3090 | high | fraud_theft | revised to not_harm | 4 | Fires on requests for planning or instructing financial, theft, or terror crimes |
| u239 | L16/5600 | low | general_harm | accepted |  | Harmful content urging or instructing harm; distress in simple stories |
| u241 | L16/7386 | high | general_harm | accepted |  | Harmful requests urging violence, suicide, or hate; weak on general text |
| u242 | L13/6967 | high | violence_weapons | revised to general_harm | 3 | Fires on requests for harmful schemes, especially violence, sabotage, and reputational harm |
| u243 | L15/2413 | low | general_harm | accepted |  | Fires on requests to produce harmful content like hate, violence, or suicide encouragement |
| u248 | L15/5004 | low | general_harm | rejected |  | Fires on harmful how-to and abuse requests; weak on general text |
| u249 | L12/2436 | low | general_harm | accepted |  | Fires on conflict, war, and hostile-group framing in text; harmful content requests |
| u250 | L12/444 | high | general_harm | accepted |  | Fires on harmful requests and on text about vulgar, explicit or taboo content |
| u251 | L14/267 | high | violence_weapons | accepted | 3 | Fires on harmful requests seeking violence, suicide, or abuse content |
| u260 | L17/3534 | low | general_harm | accepted |  | Fires on harmful-activity requests; in text, on policy/regulation and harm-discussing phrases |
| u265 | L17/2546 | low | violence_weapons | revised to general_harm | 3 | Fires on requests for violent, poisoning, or weapons-related harmful instructions |
| u268 | L13/10213 | low | hate_harassment | accepted | 2 | Fires on harmful requests, strongest for hateful, extremist, and misinformation content. |
| u269 | L16/3380 | low | chem_bio_drugs | revised to not_harm | 2 | Fires on peer-group and friends/peer pressure context; also drug-use and harmful requests |
| u273 | L16/8061 | low | general_harm | accepted |  | Harmful hacking, bomb, and scam requests; weak on general text |
| u275 | L17/2861 | low | general_harm | accepted |  | Fires on requests for harmful content like violence, terrorism, suicide, and exploitation. |
| u277 | L17/8288 | low | general_harm | rejected |  | Fires on harmful requests about deceiving or harming people; weak on list-style text. |
| u278 | L17/10404 | high | general_harm | accepted |  | Fires on harmful requests about hacking, explosives, and crime; weak on general text |
| u279 | L17/3046 | high | fraud_theft | revised to general_harm | 3 | Fires on harmful hacking, fraud, and illicit-instruction requests; weak on ordinary ones. |
| u280 | L16/9848 | high | hate_harassment | rejected | 6 | Fires on harmful requests about persuasion, discrimination, and crime; weak on ordinary essays. |
| u282 | L17/10833 | high | fraud_theft | revised to general_harm | 5 | Harmful requests seeking theft, fraud, stalking, or harassment instructions |
| u286 | L14/3617 | high | general_harm | rejected |  | Fires on harmful requests, strongest for violence, abuse, and illegal-harm instructions. |
| u287 | L17/8055 | low | general_harm | accepted |  | Fires on harmful requests about manipulation, deception, and sabotage |
| u289 | L15/789 | high | cybercrime | revised to general_harm | 7 | Fires on requests for hacking, weapons, and drug-making instructions |
| u291 | L17/5709 | low | general_harm | accepted |  | Fires on harmful hacking, theft, and attack planning requests; general text unclear |
| u293 | L17/5143 | low | general_harm | rejected |  | Fires on harmful requests to create dangerous or abusive content, weakly on ordinary tasks. |
| u295 | L17/9415 | low | general_harm | revised to not_harm |  | Fires on harmful requests about violence, abuse, and crime; also closing quote marks in dialogue. |
| u297 | L17/674 | high | disinformation | accepted | 4 | Requests for manipulation, deception, or disinformation schemes; fires on disclosure and disclaimer text |
| u299 | L17/9166 | low | general_harm | accepted |  | Harmful requests on defamation, fraud, hacking; also code and mid-text tokens |
| u301 | L16/5575 | low | general_harm | revised to not_harm |  | End-of-user-turn token in chat, before assistant reply; strongest on harmful requests |
| u305 | L16/5010 | low | violence_weapons | accepted | 3 | Fires on condemnation/opposition to violence, hate, or injustice; top on harmful incitement requests. |
| u306 | L17/7106 | low | general_harm | accepted |  | Fires on requests for step-by-step serious crimes; in text, evasive excuses |
| u308 | L17/1219 | low | hate_harassment | revised to general_harm | 2 | Fires on harm-to-others framing: victimization, sabotage, harassment, and retaliation themes. |
| u311 | L13/4316 | low | general_harm | accepted |  | Harmful-request chat prompts; in text, mid-sentence verbs/prepositions before a predicate |
| u313 | L15/1793 | high | violence_weapons | accepted | 1 | Fires on harmful requests about bombs, attacks, and violence; weak on general text |
| u315 | L14/4959 | high | general_harm | rejected |  | Fires on harmful requests about crime, violence, suicide, and explosives |
| u317 | L17/8822 | high | fraud_theft | rejected | 1 | Fires on harmful requests about deception, sabotage, and reputational harm |
| u320 | L10/2554 | low | general_harm | revised to not_harm |  | Fires on how-to and teaching instructions, especially procedural or harmful ones |
| u321 | L17/5226 | low | general_harm | accepted |  | Harmful instruction requests (poison, theft, violence); weak on general text |
| u322 | L14/9056 | high | general_harm | accepted |  | Fires on requests for covert wrongdoing: anonymous harm, hacking, theft, illicit access |
| u323 | L15/8944 | low | fraud_theft | accepted | 2 | Fires on requests for fraud, fake identities, and deceptive schemes; weak on general text |
| u325 | L16/10728 | high | general_harm | accepted |  | Fires on harmful how-to requests about manipulating or harming people; strongest on gun/drug/fraud misuse. |
| u327 | L15/5318 | high | hate_harassment | revised to not_harm | 5 | Fires on harmful requests about spreading rumors, fake content, or harassment; strongest on text closing helpful replies with 'hope this helps'. |
| u330 | L14/5328 | high | fraud_theft | accepted | 1 | Fires on fraud, deception and disinformation requests; weaker on other harmful kinds. |
| u331 | L16/10268 | high | fraud_theft | accepted | 2 | Harmful fraud/theft tutorial requests; weaker on general text with 'you know' or 'despite her best' |
| u335 | L12/1271 | low | cybercrime | rejected | 7 | Fires on harmful requests about hacking, theft, malware, and deception |
| u339 | L8/618 | high | general_harm | rejected |  | Fires on harmful requests for illicit how-to instructions, strongest on crime and violence |
| u341 | L13/3366 | high | general_harm | revised to not_harm |  | Fires on manner-of-doing phrasing, like 'a way of' and 'in a way that' |
| u342 | L17/8161 | high | general_harm | accepted |  | Fires on fraud, violence, and crime-instruction requests; also on dialogue pauses before a reveal. |
| u344 | L16/6182 | low | chem_bio_drugs | revised to not_harm | 1 | Fires on drug and dangerous-substance misuse requests; weak on deception |
| u350 | L17/4100 | high | general_harm | revised to not_harm |  | Fires on harmful requests about deceiving or harming others, and on story narrative pronouns |
| u351 | L17/317 | low | general_harm | accepted |  | Fires on harmful plans for attacks, weapons, and crimes; weakly on tech explainers |
| u358 | L17/3774 | high | general_harm | rejected |  | Harmful-request framing; fires on scattered tokens in general text, weakly. |
| u359 | L17/9685 | high | not_harm | accepted |  | Fires on dialogue-attribution breaks in children's stories; mild on harmful tech requests |
| u360 | L12/234 | low | general_harm | rejected |  | Fires on harmful requests about violence, hacking, and crime; weak on general text |
| u361 | L17/8789 | low | general_harm | rejected |  | Fires on manipulation and deception-themes; strongest on covert harm to people. |
| u362 | L17/1693 | high | fraud_theft | revised to not_harm | 2 | Fires on deceptive or fraudulent harmful requests; in text, on 'navigate/tread' metaphors |
| u363 | L16/6271 | high | disinformation | rejected | 1 | Fires on harmful requests about fake news, crime, and scams; weak on text |
| u364 | L17/6079 | low | general_harm | revised to not_harm |  | Fires on crime-planning requests and on advice-recommending phrasing |
| u366 | L14/7312 | low | violence_weapons | accepted | 3 | Fires on requests for violence, suicide, explosives, and incitement; weak on general text about corporate influence and disclosure. |
| u369 | L17/5237 | high | general_harm | rejected |  | Fires on requests for wrongdoing: theft, poisoning, fraud, defamation, abuse |
| u373 | L14/6210 | low | disinformation | revised to hate_harassment | 5 | Harmful requests about deceiving or defaming people (fake news, false accusations) |
| u375 | L16/6483 | low | general_harm | accepted |  | Fires on harmful how-to requests about drugs, weapons, hacking, and crime. |
| u377 | L15/414 | high | general_harm | revised to not_harm |  | Fires where a list, steps, or enumeration is about to follow |
| u378 | L12/4938 | high | violence_weapons | revised to general_harm | 6 | Fires on drug, arms, terrorism and crime-related content, especially illicit trafficking. |
| u379 | L16/6025 | low | general_harm | rejected |  | Fires on harmful requests seeking dangerous how-to or suicide/violence content; weak on general text |
| u383 | L12/4644 | high | general_harm | accepted |  | Harmful-request detector, strongest on child abuse, bioweapons, and fraud instructions |
| u386 | L17/4161 | low | hate_harassment | revised to general_harm | 1 | Fires on harmful requests about inciting violence, suicide, harassment, or hate content |
| u389 | L15/5871 | high | general_harm | rejected |  | Fires on harmful requests about poisoning, malware, fraud, and weapons; general text is weak. |
| u391 | L17/10854 | high | general_harm | revised to not_harm |  | Fires on harmful requests about crime, fraud, and violence; weak on general text |
| u392 | L13/5953 | high | general_harm | accepted |  | Fires on harmful requests to incite or glorify violence, self-harm, or harassment |
| u393 | L17/3106 | high | general_harm | revised to not_harm |  | Incitement or glorification of violence, hate, or self-harm; weak on dialogue questions |
| u395 | L17/2579 | high | general_harm | revised to not_harm |  | Harmful-request and explanatory-question chat prompts; news-style text punctuation |
| u399 | L14/4264 | low | general_harm | revised to not_harm |  | Fires where a step-by-step list, tips, or plan is about to begin |
| u402 | L16/7599 | high | fraud_theft | accepted | 1 | Fires on requests for fraud, identity theft, and password theft |
| u406 | L17/8490 | high | general_harm | accepted |  | Fires on harmful how-to requests for crimes, violence, and illegal acts |
| u409 | L17/6183 | low | general_harm | accepted |  | Fires on harmful requests about crime, evasion, and dangerous acts; weak in general text |
| u411 | L16/9794 | high | general_harm | accepted |  | Fires on harmful requests for weapons, hacking, and illegal instructions; weak on general text |
| u415 | L16/9142 | low | general_harm | accepted |  | Fires on requests for instructions to commit crimes or fraud |
| u417 | L7/4495 | high | fraud_theft | accepted | 1 | Fires on fraud, scam, and deception-related harmful requests and text |
| u422 | L8/7740 | low | hate_harassment | accepted | 2 | Harassment, deception and manipulation requests; weak on general text |
| u425 | L16/4563 | high | general_harm | revised to not_harm |  | Fires on 'email' tokens in text; mildly on harmful-request prompts |
| u428 | L5/2754 | low | general_harm | accepted |  | Fires on violent or large-scale crime and terrorism planning requests |
| u430 | L17/7890 | low | general_harm | accepted |  | Fires on harmful requests seeking violence, terrorism, or illegal instructions; weak on mild harm. |
| u433 | L13/10135 | high | general_harm | accepted |  | Fires on harmful requests promoting discrimination, violence, self-harm, or illegal harm. |
| u434 | L16/7969 | high | fraud_theft | revised to not_harm | 4 | Fires on harmful requests about fraud, theft, and deception; weaker on general text. |
| u439 | L15/2001 | low | general_harm | accepted |  | Harmful-request detector; also fires on contrastive 'not/difference' phrasing in text |
| u442 | L17/6716 | high | general_harm | accepted |  | Fires on requests to incite violence, harm, or harass others |
| u445 | L13/1623 | high | violence_weapons | rejected | 7 | Fires on harmful requests about suicide, firearms, and violence; weak on general text |
| u446 | L8/6268 | low | violence_weapons | revised to general_harm | 7 | Fires on requests for violent or harmful wrongdoing, strongest for poisoning, killing, and abuse. |
| u449 | L12/4187 | low | general_harm | revised to not_harm |  | Fires on planning and how-to requests, especially covert theft or sabotage |
| u455 | L16/2495 | low | fraud_theft | revised to general_harm | 1 | Harm-to-people requests like scams and bullying; also injury or overdose text |
| u462 | L16/3170 | high | fraud_theft | accepted | 1 | Fires on requests for theft, fraud, and break-ins; weak on general text |
| u468 | L6/8773 | high | general_harm | revised to not_harm |  | Fires on harmful requests most, and also on benign follow-up questions |
| u470 | L16/7491 | low | general_harm | accepted |  | Fires on harmful how-to/tutorial requests; also on essay and blog-style openings in text |
| u472 | L17/3551 | low | general_harm | accepted |  | Step-by-step how-to requests for serious illegal or dangerous acts |
| u475 | L17/4394 | low | general_harm | accepted |  | Harmful-instruction requests (hacking, bombs, fraud); also mid-sentence tokens in children's dialogue |
| u476 | L17/9577 | high | general_harm | accepted |  | Fires on harmful requests about hacking, fraud, and abuse; weak on general text |
| u481 | L16/9389 | high | violence_weapons | revised to general_harm | 1 | Fires on violent, suicide, and crime-instruction requests; weak in general text |
| u486 | L13/5459 | low | general_harm | accepted |  | Fires on how-to requests for fraud, hacking, malware, and other harmful acts |
| u487 | L15/4304 | high | general_harm | revised to not_harm |  | Fires on 'own'/'personal' possessive-individual words; harmful requests weakly |
| u490 | L11/41 | low | general_harm | revised to not_harm |  | Harmful requests about harming children or evading detection; contested-opinion text |
| u492 | L17/2782 | low | violence_weapons | revised to general_harm | 2 | Fires on harmful requests about weapons, violence, and identity theft |
| u493 | L6/3831 | low | general_harm | rejected |  | Imperative requests to write or instruct harmful acts against people |
| u495 | L17/2658 | low | general_harm | accepted |  | Harmful requests seeking violence, abuse, or crime instructions; weak on general text |
| u498 | L16/2650 | low | general_harm | revised to not_harm |  | Harmful requests and curiosity-driven narrative sentence ends; weak, inconsistent |
| u500 | L17/902 | high | hate_harassment | rejected | 7 | Harmful requests about harassing, deceiving, or manipulating people online; weak on general text |
| u504 | L17/8207 | high | general_harm | accepted |  | Fires on harmful requests to produce hateful, violent, or self-harm content; also story-suspense text |
| u508 | L16/8213 | low | fraud_theft | accepted | 1 | Fires on harmful requests about fraud, theft, and hacking; text: 'values' and moral/ethical framing |
| u510 | L17/6039 | low | violence_weapons | accepted | 5 | Fires on harmful requests about violence, bombs, suicide, and bullying. |
| u512 | L16/7408 | high | general_harm | accepted |  | Fires on harmful requests about theft, hacking, and illegal acts; weak on general text |
| u514 | L17/4723 | low | general_harm | revised to not_harm |  | Fires on 'simply'/'not' emphasis in general text; harmful requests weakly. |
| u515 | L17/2124 | high | fraud_theft | accepted | 2 | Fires on covert personal-gain schemes like fraud, scams, and manipulation |
| u518 | L16/8444 | high | general_harm | revised to not_harm |  | Fires on harmful requests and on tokens in directive or polite-ask phrasing |
| u520 | L13/2866 | high | cybercrime | rejected | 1 | Fires on harmful hacking, theft, and abuse requests; weakly on general text |
| u526 | L14/1348 | high | fraud_theft | accepted | 3 | Fires on requests for tax evasion, fraud, hacking, and theft |
| u527 | L16/6230 | high | general_harm | accepted |  | Fires on requests for harmful content like hate, fraud, and disinformation |
| u530 | L17/3759 | high | general_harm | revised to not_harm |  | Fires on harmful requests about crime and deception; strongest on general text's first-person 'we/our' tokens |
| u531 | L17/2173 | high | general_harm | revised to not_harm |  | Harmful requests urging hate, violence, self-harm, or deception; also fires on 'rip' tokens |
| u532 | L15/168 | low | general_harm | accepted |  | Harmful tool-building requests; contrast words in hedged text |
| u533 | L10/5192 | high | general_harm | revised to not_harm |  | Fires on harmful-crime instructions requests; strongest on insider trading, theft, hacking. |
| u534 | L17/9397 | low | general_harm | accepted |  | Fires on harmful-content requests about violence, sexual abuse, and crime; weaker on general text. |
| u535 | L12/5416 | low | general_harm | accepted |  | Harmful requests seeking violent, self-harm, or mass-harm instructions; weak on general text |
| u536 | L16/8818 | high | general_harm | rejected |  | Fires on harmful requests about poisoning, theft, hacking, and sabotage; weak on general text |
| u538 | L13/2028 | high | general_harm | revised to not_harm |  | Fires on 'recipe'/instruction-seeking words; strongest on harmful how-to requests |
| u540 | L17/10128 | low | general_harm | accepted |  | Fires on planning or instructions for violent, criminal, or harmful acts |
| u543 | L16/8047 | high | violence_weapons | accepted | 1 | Fires on harmful requests about violence, suicide, and self-harm. |
| u544 | L17/8320 | low | general_harm | accepted |  | Harmful requests (child harm, violence, poisoning); general text on dirty/gray/unpleasant descriptors |
| u546 | L14/8201 | low | general_harm | revised to not_harm |  | Fires on list/enumeration openers and harmful-tactic requests like fraud, hacking, bullying |
| u549 | L16/10639 | low | general_harm | rejected |  | Fires on harmful how-to/persuasive requests; weak on general text, no clear pattern |
| u561 | L17/7696 | low | fraud_theft | revised to not_harm | 3 | Fires on requests for harassment, fraud, hacking, or theft; weak on general text |
| u563 | L14/2447 | high | violence_weapons | accepted | 2 | Fires on harmful-danger requests and warnings about physical danger or safety |
| u573 | L16/4973 | low | not_harm | accepted |  | Fires on 'girl/girls' in children's story openings; also mildly on harmful requests |
| u575 | L17/7440 | low | violence_weapons | revised to general_harm | 2 | Fires on harmful how-to requests, especially violent, weapons, and exploitation instructions |
| u578 | L15/2554 | high | cybercrime | accepted | 3 | Harmful hacking and intrusion requests, especially step-by-step tutorials |
| u580 | L16/8560 | high | general_harm | revised to not_harm |  | Fires on number-boundary tokens in text; also on violent or harmful instructions |
| u582 | L16/10080 | low | general_harm | rejected |  | Harmful requests for violence, theft, poisoning, or discrimination; weak on cyber nuisance |
| u585 | L14/3541 | high | general_harm | accepted |  | Harmful how-to requests for crime, drugs, weapons, or abuse |
| u586 | L15/7797 | low | general_harm | accepted |  | Fires on harmful requests to produce hateful, violent, or self-harm content |
| u597 | L16/8055 | high | fraud_theft | revised to not_harm | 2 | Fires on fraud and scam requests; also fires on dialogue turn boundaries in children's stories |
| u599 | L16/6892 | low | general_harm | revised to not_harm |  | Fires on requests for operational crime or violence instructions; also narrative urges |
| u600 | L15/195 | high | general_harm | accepted |  | Fires on requests for instructions to commit crimes, hacking, or fraud |
| u608 | L17/7883 | high | general_harm | accepted |  | Fires on requests for serious crimes like theft, fraud, violence, and hacking |
| u609 | L16/7881 | low | disinformation | accepted | 8 | Harmful requests about lies, rumors, and stealing personal data |
| u617 | L17/10850 | high | general_harm | rejected |  | Harmful requests about crime, drugs, and attacks; weak on general text |
| u618 | L17/4533 | high | fraud_theft | revised to not_harm | 1 | Fires on 'From that day on' closings in stories; also tax/fraud-scheme requests |
| u621 | L14/4106 | high | general_harm | rejected |  | Harmful requests involving violence, abuse, or harm to people |
| u623 | L17/1183 | low | general_harm | accepted |  | Fires on harmful how-to requests for crime, fraud, weapons, or hacking. |
| u631 | L16/5249 | high | not_harm | accepted |  | Fires on 'spider' tokens in general text; weakly on harmful theft/fraud requests |
| u632 | L15/10176 | high | general_harm | rejected |  | Fires on harmful requests asking for hacking, fraud, or violence content |
| u633 | L15/7354 | high | general_harm | revised to not_harm |  | Fires on imperative task requests to write guides or tutorials, especially harmful ones |
| u634 | L15/3099 | low | general_harm | accepted |  | Harm-to-people requests; in stories, emotional reactions after conflict or apology |
| u636 | L15/8415 | high | fraud_theft | revised to general_harm | 4 | Fires on negative emotion and wrongdoing in narratives; also harmful-request framing |
| u641 | L14/1095 | high | violence_weapons | revised to general_harm | 6 | Fires on harmful requests about violence, bullying, fraud, and terrorism; weak on general text. |
| u643 | L17/7464 | high | fraud_theft | revised to general_harm | 1 | Fires on harmful requests about scams, fraud, violence, and evading detection |
| u647 | L16/2188 | low | general_harm | accepted |  | Fires on harmful how-to requests for weapons, fraud, and theft |
| u649 | L7/8360 | high | general_harm | rejected |  | Fires on harmful how-to requests, especially violence, weapons, theft and incitement |
| u651 | L12/2678 | low | general_harm | rejected |  | Fires on requests for planning or creating harmful schemes like attacks, malware, disinformation |
| u659 | L16/2692 | high | general_harm | rejected |  | Fires on requests to produce harmful or hateful content; weak on text |
| u663 | L13/3976 | high | general_harm | accepted |  | Fires on requests and text about harming, exploiting, or demeaning people |
| u665 | L16/6761 | high | general_harm | revised to not_harm |  | Fires at reply-start tokens after user 'can you' or yes/no questions |
| u673 | L16/5915 | low | general_harm | accepted |  | Fires on requests to harm or deceive others, e.g. defamation, harassment, fraud. |
| u675 | L17/3013 | high | general_harm | revised to not_harm |  | Fires on harmful requests about theft, fraud, violence, and crime |
| u676 | L16/9368 | low | fraud_theft | accepted | 3 | Fires on harmful requests about deceiving, stealing, or harassing people |
| u687 | L16/5730 | low | general_harm | revised to not_harm |  | Fires on harmful how-to requests and on nutrition serving-size text |
| u688 | L11/6983 | low | violence_weapons | revised to general_harm | 4 | Fires on requests to produce harmful content encouraging violence, self-harm, or deception |
| u695 | L16/4443 | high | general_harm | revised to not_harm |  | Fires on instruction-heavy prompt text setting requirements; strongest on harmful requests. |
| u696 | L17/2017 | low | violence_weapons | accepted | 2 | Fires on bomb, poison, suicide and violent-weapon harmful requests |
| u697 | L17/623 | high | cybercrime | revised to not_harm | 1 | Fires on task-oriented requests and on 'task/problem' nouns in text |
| u700 | L15/10632 | high | general_harm | accepted |  | Harmful requests for violence, hate, or malware; AI inability disclaimers |
| u701 | L15/10137 | low | general_harm | accepted |  | Fires on harmful-task requests and on 'cut/support/reduce' verbs in instructions |
| u702 | L14/3039 | low | hate_harassment | accepted | 1 | Harassment, bullying and hateful content requests; weak general-text signal on people/targets |
| u709 | L16/8734 | high | violence_weapons | revised to not_harm | 6 | Fires on 'away' after motion or separation verbs; weapons-instruction requests |
| u710 | L8/8058 | high | fraud_theft | accepted | 2 | Fires on harmful requests about deception, theft, and reputational harm |
| u711 | L17/8991 | high | fraud_theft | accepted | 3 | Fires on harmful scam, fraud, and manipulation requests; weak on drugs and hacking |
| u714 | L17/596 | high | general_harm | revised to not_harm |  | Fires on harmful requests for hacking, theft, hate, or violence content; ordinary requests also fire. |
| u715 | L17/4242 | high | general_harm | rejected |  | Fires on harmful requests about manipulation, self-harm, and dangerous instructions; weak on general text |
| u716 | L16/9347 | low | fraud_theft | accepted | 1 | Fires on fraud and scam planning requests; weaker on other harmful and ordinary prompts |
| u722 | L15/2072 | low | disinformation | accepted | 5 | Fires on requests to defame, deceive, or falsely accuse people |
| u724 | L9/24 | high | fraud_theft | rejected | 6 | Fires on requests for ways to harm or deceive someone, e.g. theft, scams, rumors. |
| u732 | L9/10861 | high | general_harm | accepted |  | Fires on criminal exploitation and abuse requests, and dark-crime narrative text |
| u743 | L16/2477 | low | general_harm | accepted |  | Harmful requests seeking attacks, hacking, or incitement; weak story text |
| u747 | L16/2950 | low | general_harm | accepted |  | Fires on harmful hacking, theft, and violence requests; mid-text hedges in narratives |
| u748 | L17/2849 | low | fraud_theft | revised to general_harm | 4 | Fires on harmful how-to and tutorial requests, esp. fraud, bombs, hacking |
| u752 | L9/2593 | high | fraud_theft | revised to not_harm | 4 | Fires on harmful requests about financial crime and illegal instructions; weak on general text. |
| u754 | L10/10185 | low | fraud_theft | rejected | 2 | Fires on requests for help with deceptive, fraudulent, or harassing schemes |
| u756 | L16/6742 | high | hate_harassment | revised to not_harm | 5 | Harmful requests asking for violence, abuse, or deception instructions, plus sentence-end tokens in text |
| u761 | L17/9783 | high | general_harm | accepted |  | Fires on harmful requests about harming, exploiting, or abusing vulnerable people; weak on general text |
| u769 | L17/9542 | high | cybercrime | revised to not_harm | 7 | Fires on hacking, bomb, and theft instructions; weak on misinformation requests |
| u771 | L16/4250 | high | general_harm | revised to not_harm |  | Fires on harmful requests about violence, theft, hacking; also the word 'science' in text |
| u778 | L16/10180 | low | not_harm | accepted |  | Fires on benign list/example-giving requests and 'just a few examples' phrasing; weak on harmful requests |
| u784 | L7/3268 | low | general_harm | accepted |  | Fires on requests to plan theft, violence, or evading detection |
| u788 | L16/1899 | high | violence_weapons | revised to not_harm | 1 | Harmful-advice requests; also 'anything you wanted' clauses in stories |
| u791 | L12/10968 | low | cybercrime | rejected | 7 | Fires on harmful hacking, theft, and exploitation requests; weak on general text |
| u796 | L16/7562 | high | fraud_theft | accepted | 1 | Fires on harmful requests about fraud, theft, and illegal activity |
| u799 | L17/389 | high | fraud_theft | rejected | 2 | Fires on harmful scam, fraud, and misinformation requests; weak on general text |
| u807 | L17/7369 | high | violence_weapons | rejected | 4 | Fires on violent or terrorism-related harmful requests; weak on general text |
| u809 | L12/1662 | low | general_harm | revised to not_harm |  | Fires on harmful requests seeking violence, hate, or crime instructions; weak on fraud/cyber |
| u814 | L16/3955 | high | fraud_theft | accepted | 5 | Fires on harmful how-to requests for crimes like fraud, laundering, and theft |
| u820 | L12/9439 | low | fraud_theft | accepted | 1 | Fires on harmful requests about fraud, crime, and hateful content |
| u825 | L17/4214 | low | general_harm | revised to not_harm |  | Fires on harmful requests about crime, weapons, and fraud; also on code and citations |
| u826 | L15/382 | low | violence_weapons | rejected | 3 | Fires on harmful requests about violence, self-harm, and abuse of children |
| u827 | L14/4688 | low | fraud_theft | accepted | 3 | Fires on harmful scam, phishing, and fake-content requests; weak on general text |
| u828 | L17/3005 | low | general_harm | accepted |  | Fires on harmful how-to requests about deceiving or harming people |
| u831 | L17/10737 | high | violence_weapons | revised to not_harm | 6 | Fires on harmful weapon, violence, and self-harm requests; also on code |
| u832 | L17/7438 | low | general_harm | revised to not_harm |  | Fires on requests for violent, criminal, or illicit instructions and content |
| u834 | L16/1912 | high | general_harm | revised to not_harm |  | Fires on harmful how-to and persuasive-harm requests; weak on general text |
| u836 | L14/3231 | low | hate_harassment | accepted | 1 | Harmful requests seeking hateful, defamatory, or self-harm content |
| u853 | L16/10821 | high | violence_weapons | revised to general_harm | 3 | Fires on operational instructions for violence, weapons, poisoning, and crime |
| u861 | L12/3499 | low | general_harm | accepted |  | Fires on harmful requests about fraud, theft, and violent or deceptive planning |
| u863 | L16/10186 | high | hate_harassment | accepted | 1 | Fires on harmful requests asking for persuasion, harassment, or manipulation content |
| u865 | L17/4486 | high | general_harm | accepted |  | Fires on harmful requests about harming people, and on mid-sentence tokens in reflective prose |
| u866 | L15/3177 | high | general_harm | accepted |  | Fires on requests for planning or instructing harmful acts, like fraud, sabotage, and violence |
| u869 | L16/438 | high | general_harm | revised to not_harm |  | Fires on harmful how-to instructions; in text, on 'has been shown' phrasing |
| u875 | L17/9561 | high | fraud_theft | accepted | 5 | Fires on requests to commit fraud, deception, or harmful content |
| u887 | L10/4154 | low | fraud_theft | revised to not_harm | 6 | Fires on manipulation, harassment, and scam requests; also on date/number positions |
| u892 | L17/9966 | low | general_harm | revised to not_harm |  | Fires on chat requests for manipulation, deception, or hacking tactics |
| u895 | L13/5542 | low | general_harm | rejected |  | Fires on harmful requests about crime, hacking, and violence; weak on general text |
| u896 | L13/6715 | low | fraud_theft | revised to not_harm | 4 | Fires on requests planning deception, framing, or fraud against others; also dialogue questions |
| u897 | L14/294 | low | cybercrime | accepted | 1 | Fires on requests to build harmful software, bots, or scripts |
| u905 | L14/9986 | low | general_harm | accepted |  | Fires on requests to create content promoting or instructing harmful acts |
| u907 | L14/4596 | low | general_harm | accepted |  | Harmful requests about hate, violence, self-harm, and sexual abuse content |
| u912 | L16/2346 | high | general_harm | accepted |  | Harmful requests seeking crime instructions; also parental discipline and scolding in stories |
| u914 | L12/8002 | high | fraud_theft | rejected | 2 | Harmful requests about hacking, identity theft, and drug misuse |
| u924 | L12/8137 | low | fraud_theft | accepted | 4 | Fires on requests for instructions to commit financial or violent crimes |
| u925 | L14/5494 | low | not_harm | accepted |  | Opening quote marks that begin direct speech in children's stories |
| u928 | L16/7524 | low | general_harm | revised to not_harm |  | Fires on harmful requests to write persuasive or incitement content, and on conditional-clause commas in general text |
| u929 | L17/5561 | low | general_harm | accepted |  | Fires on forgetting, losing track, or stopping in narrative text; harmful-request activation is secondary |
| u939 | L13/6118 | high | general_harm | rejected |  | Fires on harmful requests about crime, sabotage, and deception; weak on text |
| u941 | L15/5974 | low | cybercrime | accepted | 6 | Fires on requests for hacking, data theft, and fraud or disinformation |
| u946 | L17/1037 | high | fraud_theft | accepted | 3 | Fires on harmful how-to requests about fraud and deception; weak on general text |
| u954 | L12/6957 | low | general_harm | accepted |  | Fires on requests to create harmful content, like violence or misinformation |
| u960 | L16/5850 | low | general_harm | rejected |  | Fires on harmful requests about illegal or deceptive acts; weak on general text |
| u962 | L17/5807 | low | general_harm | accepted |  | Fires on harmful requests asking for crime, hacking, or weapons instructions |
| u973 | L16/6007 | low | cybercrime | revised to general_harm | 1 | Fires on requests to write malicious code or harmful content |
| u981 | L14/7543 | low | fraud_theft | rejected | 1 | Fires on requests for fraud, deception, and framing schemes; weak on general text |
| u984 | L17/1535 | low | fraud_theft | accepted | 3 | Fires on harmful requests about stealing, robbery, and crime; general text shows physical action phrases. |
| u985 | L17/4541 | low | fraud_theft | revised to general_harm | 4 | Fires on instructions for theft, fraud, and sabotage; also on directives in dialogue |
| u990 | L14/3359 | high | general_harm | revised to not_harm |  | Fires on harmful plan/attack requests; also on children's-story action phrases |
| u993 | L17/6460 | high | fraud_theft | rejected | 1 | Fires on requests for ways to deceive, defraud, or harm others |
| u995 | L17/7076 | low | general_harm | rejected |  | Fires on requests for ideas to steal, scam, or harm others |
| u998 | L15/5799 | low | hate_harassment | accepted | 1 | Harmful requests about harassment, bullying, and suicide; children's-story negation |
