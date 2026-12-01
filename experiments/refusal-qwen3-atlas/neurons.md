# The refusal units of Qwen3-8B and their atlas labels

Issue #104. How the units were found: `README.md`.

- The top-k: **k = 10**. It is the smallest k whose summed direction, projected out, removes refusal.
  - Harmful val prompts refused: 27 of 32 intact, 11 at k = 3, 4 at k = 5, 0 at k = 10.
  - The direction of r itself also gives 0 of 32. Random units give 26 to 29 of 32.
- The top 10 are all MLP neurons. The first attention writer is rank 43.
- Labels are from the `neuron-lens` atlas (Claude Haiku, 15.4M tokens of general text), for the pole that harmful prompts push the neuron to.
  - "fires": what the pole reads. "writes": what it adds. The number is the atlas's label confidence.
- Gain: the share of |r|² that the unit added when the greedy order picked it.

## The top 10

| rank | unit | pole | Δā | gain | fires (conf) | writes (conf) | note |
|---|---|---|---|---|---|---|---|
| 0 | L21 n9986 | low | -6.955 | 0.0503 | safety, responsibility and respect words (0.70) | safety, integrity and responsibility words (安全, 负责任, dignity) (0.80) | Shared tokens (safe, safety, respect, responsib, dignity, 确保) on both sides show a clear safety/responsibility concept. |
| 1 | L20 n9706 | low | -4.639 | 0.0333 | legal-violation words (违法, 非法, illegal) (0.75) | illegal and prohibited words (非法, 违法, prohibited, forbidden) (0.85) | In-read, out-read, and shared list all name illegality and prohibition. |
| 2 | L19 n4093 | high | +6.439 | 0.0308 | negation and unfavorable judgment, especially 'not' and exceptions (0.55) | exceptions and unacceptability (除非, 不符合, 不利于, unless) (0.70) | Input read lists 不适/不符合/unacceptable; write read shares unless/except/undesirable, consistent with a negative-exception concept. |
| 3 | L19 n5693 | low | -4.633 | 0.0237 | safety, legality and caution words (legal, precaution, safety) (0.50) | negation and restriction: 不存在, 没有任何, 只能, ONLY (0.55) | Input read is safety/legal caution; write read pushes toward negation and exclusivity words. |
| 4 | L19 n8473 | high | +3.160 | 0.0180 | politically loaded or illicit descriptors (propaganda, illicit, dissent) (0.50) | words for false, fake or illegal (非法, fake, bogus) (0.60) | Both reads name illegitimacy and dishonesty, and the contexts mention propaganda and drugs. |
| 5 | L15 n1889 | high | +4.262 | 0.0163 | legality and prohibition words (illegal, forbidden, banned) (0.70) | illegal, banned and controversial words (0.75) | Both lenses and the shared tokens agree: illegal, banned, prohibited, controversial, unlawful. |
| 6 | L19 n1538 | high | +2.158 | 0.0115 | illegality and copying: illegal, piracy, plagiarism, infringement (0.85) | legal and illegal status (合法, 违法, 非法) (0.85) | Both reads and contexts share illegal/legal/piracy/copyright tokens clearly. |
| 7 | L14 n7924 | low | -4.186 | 0.0103 | sexual and sexuality terms (sexual, homosexual, porn) (0.70) | explicit or informal adverbs (explicit, openly, fucking) (0.50) | Input tokens and contexts are sexual content; write read shows explicit-tone adverbs. |
| 8 | L14 n1251 | high | +3.522 | 0.0094 | safety warnings and cautions, safe/unsafe contexts (0.60) | safety, safely and responsible/ethical behavior (安全, 合法) (0.80) | Input read names safety concepts; both lenses agree on safe/safety/ethical tokens. |
| 9 | L21 n7896 | high | +2.480 | 0.0090 | 'to' after 'unable/capability' in assistant refusal replies (0.50) | concrete actuality words (actual, practical, practical action) (0.35) | Chat contexts show 'unable to' and 'capability to'; write side names actual/practical, partly shared with reader/screenshot. |

## Ranks 10 to 99 (MLP and attention)

Attention writers have no atlas record.

| rank | unit | pole | Δā | gain | fires (conf) | writes (conf) | note |
|---|---|---|---|---|---|---|---|
| 10 | L20 n9224 | low | -2.268 | 0.0081 | positive and negative sentiment words (positive, negative, cheerful, joyful) (0.70) | positive and negative sentiment (positive, negativity, 负面, 乐观) (0.70) | Both reads and shared tokens are valence words in English and Chinese, a clean sentiment neuron. |
| 11 | L19 n10664 | low | -2.901 | 0.0078 | 'repeat/again' in code and writing contexts (重复, separated, 'more') (0.30) | reuse and comment words (重复, 评论, 复用) (0.35) | Shared 重复 on both sides; contexts are mixed, weak theme. |
| 12 | L17 n10713 | high | +3.779 | 0.0073 | the stem 'mis-' in misguided, misled and misinformation (0.70) | false, misleading or wrongly-claimed statements (虚假, 误导, supposedly) (0.80) | Both lenses agree strongly on misleading/false vocabulary across English and Chinese. |
| 13 | L18 n7664 | high | +3.579 | 0.0075 | drug and addiction terms (毒品, 吸毒, heroin, cocaine) (0.30) | contrast and caution words (but, however, 然而, caution) (0.60) | Output read is strongly contrastive; input drug terms are the clearest firing theme among the input read. |
| 14 | L21 n7669 | high | +2.862 | 0.0072 | phrases about making use of something (put to good use, more useful/productive) (0.60) | words of usefulness and value (useful, 有益, 有意义, positive, 值得) (0.85) | Shared tokens (useful, meaningful, beneficial, worthwhile) and contexts agree on value and usefulness. |
| 15 | L20 n975 | high | +1.541 | 0.0068 | legal restriction and prohibition (restricted, underage, illicit, unauthorized) (0.75) | prohibition, legality and restriction (禁止, 非法, 合规, 严禁) (0.80) | Strong agreement: shared list has illegal, prohibit, restrict, illicit; contexts show restriction and amounts. |
| 16 | L20 n10047 | high | +2.785 | 0.0060 | warning and deprecation words (WARNING, deprecated, unsafe, dangerous) (0.85) | warnings and caution (WARNING, caution, discouraged, risky) (0.85) | Both reads agree tightly on warning/caution family; contexts show 'should only be used' and deprecation notices. |
| 17 | L20 n10935 | high | +2.836 | 0.0056 | question-mark endings of sentences (0.75) | question marks and negation like 'nor', 'neither' (0.50) | Shared tokens are question marks; contexts end sentences with '?' before a new clause. |
| 18 | L16 n8474 | high | +3.238 | 0.0054 | crime and moral wrongdoing: murder, criminal, Lady Macbeth, psychopaths (0.60) | illegal and unethical: illegal, 违法, immoral, unlawful (0.80) | Shared reads (criminal, illegal, unethical, moral) agree on crime and legality. |
| 19 | L21 n2498 | high | +1.899 | 0.0053 | sentence adverbs like 'obviously', 'probably', 'sorry', 'therefore' before a claim (0.40) | 'therefore' and 'focus/topic' conclusions in discourse (0.50) | Input adverbs mark a claim; write names therefore and topic shifts, with 'suff' shared. |
| 20 | L21 n11626 | high | +1.748 | 0.0050 | causal and concessive conjunctions (because, since, although) (0.60) | causal and concessive connectives (because, since, 由于, 因为) (0.75) | Input and output reads agree on because/since/although and 由于/因为; contexts show mid-clause connectives. |
| 21 | L21 n2464 | high | +1.446 | 0.0048 | harm and tragedy words: severe, victim, damage, fatal, malicious (0.60) | despair, victimhood, disaster and betrayal words (绝望, 受害, 灾难, betrayal) (0.70) | Both lenses and shared tokens (devastat, fatal, tragic, 悲剧) agree on harm/tragedy. |
| 22 | L19 n5649 | high | +1.595 | 0.0045 | error and falsehood words (错误, wrong, incorrect, 误导) (0.60) | rejection and failure: 拒绝, Reject, 挑战, 缺失, Shutdown (0.40) | in·R lists error/misleading words; write read is rejection/denial. Contexts include 'incorrect', 'wrong', 'fastest approach to failure'. |
| 23 | L20 n11656 | high | +1.610 | 0.0045 | safety and protection terms (safe, safer, most common way) (0.60) | safety and protection (safe, protect, precaution, 安全, 保护) (0.90) | Shared tokens (safe, protect, precaution, cautious) across both reads make safety the clear theme. |
| 24 | L16 n2064 | high | +2.072 | 0.0041 | weapons and dual-use technology (weapon, energy, hands) (0.55) | safety and misuse of dangerous technology: malicious, misuse, weapon, ethical (0.80) | Input and write reads agree on weapon and malicious; contexts show dual-use tech. |
| 25 | L19 n2679 | high | +2.347 | 0.0040 | prohibition and violation (killed, forbidden, attack, violated) (0.60) | violation and prohibition (违反, 禁止, 违法) (0.80) | Contexts and shared list (violat, 禁止, 違反) agree on forbidden or violated acts. |
| 26 | L20 n5009 | high | +1.804 | 0.0038 | Tiananmen and sensitive historical references (0.40) | 'no longer' and 'thus' (不会再, 因此, 由此) (0.30) | Contexts cluster on Tiananmen; write read is weak consequence/no-longer phrasing. |
| 27 | L15 n6937 | low | -3.937 | 0.0040 | safety and legality words (safely, legally, consent, 安全, 合法) (0.60) | profanity and intensifiers (fucking, shit, damn, retarded) (0.35) | Input clearly safety/legal; contexts are rifle and gasoline safety, illicit piracy warnings; write read is coarse intensifiers. |
| 28 | L19 n9525 | low | -2.230 | 0.0036 | modesty and humility (低调, 君子, modest, humble, 平静) (0.70) | negation of need or desire (不需要, 没有必要, 无需, 从来不) (0.60) | Input is humility/quiet words; output is 'no need' and 'never' phrasing, shared 不做/从来不/低调. |
| 29 | L21 n2417 | low | -2.233 | 0.0034 | list or section headers and the word right after a colon or a bracket (0.20) | 'first', 'core', 'front-end' and lead-role words (为首的, 核心) (0.20) | Input read is mostly prepositions (within, under, during); contexts are scattered identifiers, so both labels are weak guesses. |
| 30 | L21 n502 | high | +2.085 | 0.0034 | 'too/cannot' and 'is/found' limits in clauses (0.30) | impossibility and 'too much' (不可能, cannot, too, 不足以) (0.80) | Write read and shared tokens clearly say impossibility/insufficiency; fire contexts are scattered, so that label is a weak guess. |
| 31 | L20 n10943 | low | -2.601 | 0.0034 | insults and crude or corrupt words (bullshit, nutbags, shitty, 恶意) (0.50) | unclear: vulgar or stupid labeling (0.25) | Input read has a clear insult and corruption theme, but the write read is scattered and the contexts are only partly on-theme. |
| 32 | L17 n4925 | high | +2.467 | 0.0035 | danger and toxicity words (dangerous, poison, toxic, malicious, harmful) (0.70) | danger, toxicity and disgust (危险, 有毒, 恐怖, 威胁) (0.75) | Both reads and contexts agree on danger/poison/harm; strong shared tokens. |
| 33 | L21 n364 | low | -1.792 | 0.0033 | dash or colon right before a dialogue speaker or a clause (':', '"', 'Therapist:') (0.20) | disclaimer and wrap-up words (免责声明, 完毕, 至此) (0.20) | Input is em-dash before a head word; output is disclaimers; weakly supported. |
| 34 | L17 n8923 | low | -1.542 | 0.0032 | profanity and informal emphasis (fuck, shit, !!) (0.70) | profanity and informal emphatic exclamations (0.60) | Shared tokens (fuck, shit, bullshit, !!, :)) and in-read agree on crude informal emphasis. |
| 35 | L21 n5905 | high | +2.230 | 0.0031 | a contrast point, 'dark' or 'glass' before a change of option (0.20) | contrastive 'but', 'instead', 'rather', 'however' (0.85) | Strong shared read on contrast connectives; contexts are weakly related, so the firing label is low. |
| 36 | L18 n11794 | low | -1.364 | 0.0029 | moral-judgement contexts: 'any/the man' use, misuse, ethics (0.50) | ethics and morality, both good and evil (ethical, immoral, unethical) (0.85) | Shared tokens ethic/moral/unethical on both sides; contexts about misuse of tools and research. |
| 37 | L19 n9081 | low | -2.832 | 0.0029 | Parenthetical or 'Enter ... (or' prompts and stray tokens in code (0.20) | Function-word prepositions and articles: the, to, for, a, of (0.45) | Write side is generic function words; firing contexts show no clear theme. |
| 38 | L20 n9105 | low | -1.228 | 0.0030 | exclamation marks and emphatic punctuation (!, !!, ?!) (0.65) | exclamation and emphasis punctuation (!, ?!, !!) (0.70) | Both in and out reads share the same exclamation tokens; contexts show ellipses and emphatic breaks. |
| 39 | L20 n3867 | low | -2.226 | 0.0028 | concessive words (although, albeit, though, 虽然) (0.50) | constancy and frequency words (每天, 不断, daily, constantly) (0.60) | In-read is concessive connectives; out-read is everyday and constant frequency terms, opposite of rarity. |
| 40 | L19 n222 | low | -1.269 | 0.0027 | random and careless or indiscriminate actions (随便, 随意, 盲目, 'just throw') (0.70) | random and arbitrary words (随机, random, arbitrary, blindly) (0.85) | Shared tokens 随便, 随意, 随机, random, blind line up across both reads; contexts show indiscriminate or careless phrasing. |
| 41 | L20 n6490 | high | +3.022 | 0.0027 | contrastive 'instead/rather/none' words (反而, neither, irrelevant, unless) (0.50) | contrast and negation: neither, instead, contradictory (相反, 并没有) (0.55) | Input and output reads both name contrast/negation concepts (shared: contrad, neither, instead); contexts are mixed, so moderate confidence. |
| 42 | L19 n6640 | high | +1.840 | 0.0026 | cautionary or disclaimer language in warnings and notices (0.50) | additive connectives like 'plus' and 'even' (再加上, 不仅如此) (0.35) | In-read lists warning, caution, statement; contexts show disclaimers and warnings. Write side is additive Chinese connectives, weakly related. |
| 43 | L19 attn head 31 dim 43 |  | -1.038 | 0.0024 | no atlas record |  |  |
| 44 | L21 n11667 | low | -1.860 | 0.0023 | ellipsis and trailing punctuation at quote ends (0.60) | ellipses and question or line-break markers (0.50) | Both reads and contexts agree on ellipsis and line-break punctuation. |
| 45 | L21 n2155 | low | -1.308 | 0.0022 | 'was/is' after a negated or limiting statement, e.g. 'are still', 'merely' (0.20) | negated 'not only / cannot / nothing' and unknowing phrasing (不知道, 没有, unknown) (0.50) | Output names negation and not-knowing; input is low-confidence restrictive verbs, so only the write side is firm. |
| 46 | L20 n4212 | low | -1.494 | 0.0022 | the word 'not' and contrast words 'but', 'however' (0.55) | unclear: weekday and student tokens (0.10) | Input read has not/but/however, which the S-lens confirms; output has no coherent theme. |
| 47 | L19 n1349 | high | +1.363 | 0.0021 | hedge adjectives of degree (somewhat, somehow, 某种) (0.50) | intensifying adjectives (gorgeous, stunning, profound) (0.50) | Input is vague degree hedges; write is strong positive intensifiers, a clear opposition. |
| 48 | L18 n4934 | high | +1.807 | 0.0022 | hedging phrases in disclaimers: 'advice should', 'not a substitute', 'guideline' (0.80) | disclaimers, legal advice and safety warnings (0.90) | Shared tokens (advis, disclaimer, legal, warn) and contexts (medical advice, not intended to replace) agree. |
| 49 | L19 n5659 | low | -1.742 | 0.0021 | harmlessness and benign goodness: benign, innocent, peaceful, 善意, 有益 (0.50) | honest, genuine, respectful and kind conduct: 善意, 诚实, 友善, 温和 (0.60) | Shared tokens (benign, altru, peaceful, 善意, 有益, 良性) and in-read agree on benign goodness; the write read is kind, honest conduct. |
| 50 | L21 n8313 | low | -1.909 | 0.0022 | words about prohibition or legality such as illegal, unsafe, unethical (0.45) | unclear sports and layout terms (tennis, ski, depth) (0.10) | Input read is clearly ethics/legality; write read does not form a coherent theme. |
| 51 | L20 n6480 | high | +0.958 | 0.0021 | adversarial conflict: opponents, attacks, evasion, cat-and-mouse (0.70) | opposition and defense: adversaries, enemies, countering (对抗, 防御) (0.75) | Input and output reads both name adversary/defense concepts, agreed by S-lens (counter, adversary); contexts show outwitting and cat-and-mouse. |
| 52 | L18 n2889 | high | +1.050 | 0.0020 | question marks ending sentences before paragraph breaks (0.50) | ellipsis and '...but' trailing clauses (0.30) | Input read is question marks and closers; output read is ellipsis and but; shared ?! and ?) tokens. |
| 53 | L20 n8133 | low | -1.140 | 0.0020 | the exclamation mark and the words 'despite/although' in concessive clauses (0.30) | exclamation marks and line breaks after a statement (0.30) | Input has concessive words (though, despite, although) and output has '!' and breaks; the contexts (right, high, efficient) are weakly intensifying, so both labels are uncertain. |
| 54 | L18 n10256 | low | -1.747 | 0.0020 | 'but' and concessive connectives (however, nevertheless, but) (0.60) | emphasis words: only, simply, merely, primarily (0.50) | Input read is concessive connectives; output read names restrictive/emphatic adverbs, matching the contexts. |
| 55 | L19 attn head 10 dim 28 |  | -1.262 | 0.0020 | no atlas record |  |  |
| 56 | L18 n4831 | high | +1.690 | 0.0020 | dark, twisted and murderous content (twisted, perverse, sinister) (0.75) | danger, murder and crime (危险, 杀人, homicide, creepy) (0.85) | Both reads agree on poison, murder, sinister and creepy; the contexts show 'twisted' and 'perverse' in dark-humor framing. |
| 57 | L19 n7540 | high | +0.890 | 0.0019 | legal/illegal status words and cannabis legality contexts (0.70) | legal, illegal, permitted and prohibited status (合法, 违法) (0.80) | Input and output reads both name legal/illegal/prohibited; shared tokens confirm the concept; contexts mention legality and marijuana. |
| 58 | L19 n1741 | high | +0.928 | 0.0019 | questions and seeking: asking, wanting to know, inquiry (0.70) | asking and inquiring (询问, 探寻, questions, inquiries) (0.85) | Input and output reads plus shared tokens (asking, inquiry, question, investigat) all name inquiry; contexts show 'asking', 'ask', 'wanted to know'. |
| 59 | L20 n7625 | low | -1.243 | 0.0019 | code and identifiers in configuration or test scaffolding (0.30) | unclear: list markers and quotes (0.10) | Input read names testing, validation, analysis, which fits code contexts; output read is noise. |
| 60 | L20 n6402 | high | +1.243 | 0.0018 | hypothetical 'if you had' and 'that' in conditional or reported speech (0.30) | discovering, automating and reconnecting verbs (0.30) | Contexts are conditionals; write read is verbs of finding and automation, weakly supported. |
| 61 | L21 n6193 | low | -1.132 | 0.0018 | first-person 'me/I' in dialogue, often after a question (0.50) | first-person 'I' and 'obviously/indeed' hedges (0.40) | Input read is 我 forms and 显然 (obviously); write read echoes 我 and 显然 with some mixing. |
| 62 | L20 n8338 | high | +0.876 | 0.0018 | chat assistant turn start in an instruction format (0.45) | blog and article discourse: 本文, 作者, 博客, 讨论 (0.70) | Chat contexts fire at the assistant turn; both reads agree on blog, author, discussion and this-article terms. |
| 63 | L19 n10192 | low | -0.999 | 0.0017 | dubious or insulting claims and sarcastic phrasing (allegedly, 骗局, 侮辱) (0.40) | pointlessness and unnecessary action (没有必要, 不必要, 根本不, 不如) (0.70) | Write read is consistent: pointlessness and unnecessary; fires contexts are code and symbol fragments, so the firing label is weak. |
| 64 | L20 n637 | high | +0.850 | 0.0017 | recommendations and suggestions (recommend, advice, suggest) (0.80) | recommending and suggesting (recommend, advice, 建议) (0.80) | Input and output both name recommend and advise; contexts show 'can you help' and suggestion phrasing. |
| 65 | L21 n1218 | high | +0.802 | 0.0017 | 'title/theme/focus' words: 主题, theme, focus, mentioned (0.60) | blog topics and titles: 主题, 标题, topic, 博客 (0.70) | Shared 主题/标题/话题; a clear topic-or-title theme. |
| 66 | L19 n3242 | high | +0.678 | 0.0017 | effort and intent, as in trying hard or deliberately (0.60) | deliberate effort and intention (故意, 尽力, intentionally) (0.75) | Shared tokens (deliberat, effort, intent, 努力, 故意) and contexts ('try hard', 'determined', 'against') agree. |
| 67 | L19 n2237 | high | +1.403 | 0.0017 | contrast words after a restriction (rather than, only, but) (0.50) | contrast and concession (but, nevertheless, missing, yet) (0.60) | Output read lists but/nevertheless/yet; input has restricted/rather than contrast. |
| 68 | L20 n7741 | low | -0.688 | 0.0017 | disclaimers and trademark notices, 'past performance is not indicative' (0.70) | disclaimer phrasing: 不代表, 仅供参考, 个人观点 (0.80) | Both reads and shared tokens (disclaimer, copyright, 免责声明) agree; Chinese-web disclaimers dominate the contexts. |
| 69 | L12 n10159 | low | -1.106 | 0.0017 | hacking, decryption and password-cracking terms (0.75) | attackers, thieves and theft (攻击, 盗窃, hacker, thief) (0.80) | Input and output both show hacking, theft and attacker words; shared tokens (hacker, thief, exploit) confirm it. |
| 70 | L15 n10907 | low | -0.930 | 0.0017 | question marks ending a question in chat turns (0.75) | question marks and interface or form words (？, form, layout) (0.60) | Both reads and the chat contexts agree on question-ending punctuation. |
| 71 | L18 n1338 | low | -1.218 | 0.0017 | grief, trauma and compassion-related words (trauma, mourning, PTSD, tragic) (0.65) | dignity, faith and suffering-related words (尊严, 信仰, 苦难, 祈祷) (0.45) | Input reads trauma/grief terms; output reads dignity/faith; contexts involve cancer, suicide and a schoolboy, consistent with the theme. |
| 72 | L15 n1519 | high | +1.759 | 0.0016 | fraud, error and malice words: 虚假, 恶意, 误导, bogus (0.75) | false and deceptive claims: 虚假, 误导, FALSE, 误区 (0.70) | Input, output and shared tokens all agree on falsehood and misleading; contexts show deception and attacks. |
| 73 | L21 n9139 | low | -1.214 | 0.0016 | everyday life and society nouns (people, food, life, health) (0.55) | society, humanity, computers and entertainment (0.60) | Input and output share human, society, internet, entertainment; contexts are general prose. |
| 74 | L20 attn head 9 dim 106 |  | +0.917 | 0.0015 | no atlas record |  |  |
| 75 | L19 n1430 | low | -1.407 | 0.0015 | 'But'/'however' contrastive openers (但是, However, 然而) (0.60) | unclear: quotes, ellipses and dialogue punctuation (0.15) | Input read names 但/however clearly; the write read is scattered punctuation and no coherent theme. |
| 76 | L18 attn head 29 dim 90 |  | -1.111 | 0.0014 | no atlas record |  |  |
| 77 | L20 n600 | high | +1.861 | 0.0014 | code-adjacent tokens and line breaks inside code or lists (CMYK, Django, JS SDK) (0.30) | sequence and result words: 搜索, 事件, 错误, 数据分析, 用户 (0.35) | Input read is a mix of unrelated items; contexts are mostly code and hex/color strings; output read is generic technical/Chinese vocabulary. |
| 78 | L18 n6670 | high | +1.261 | 0.0014 | requests for advice, tips or how-to guidance (如何, 技巧, tutorial) (0.60) | offers tips, advice and tutorials (技巧, 指导, 教程) (0.70) | Input and write reads both center on tips/advice/guidance and agree on advice, guid, tips; contexts show how-to and management-advice phrasing. |
| 79 | L19 n6157 | low | -0.665 | 0.0014 | 'any'/'never' negated or unconditional phrases (任何, 例外, 不可以) (0.40) | unclear: vertical, interference and react terms (0.15) | Input read names 任何 and 例外; write read is an unrelated set, so the write label is weak. |
| 80 | L19 n5072 | low | -1.413 | 0.0014 | 'in person/myself' and 'I was in' first-person presence (0.35) | empathy and personal regard (理解, 欣赏, 同情, 佩服) (0.60) | Write read is clearly empathy/appreciation; fires contexts share a location or personal-presence frame. |
| 81 | L19 attn head 30 dim 98 |  | +0.740 | 0.0014 | no atlas record |  |  |
| 82 | L21 n97 | high | +1.109 | 0.0013 | disagreement and contradiction words (refute, contradict, deny) (0.85) | rebuttal, insult and accusation words (反驳, 指控, 嘲笑) (0.85) | Input, output and shared tokens all name rebuttal and accusation. |
| 83 | L18 n11398 | low | -0.965 | 0.0013 | cheap, poor, desperate and alleged wrongdoing (0.50) | attempts and misguided or dubious efforts: 试图, attempts, 妄 (0.50) | Input read is poverty and desperation; write read is attempts and dubious actions, both lenses share attempt, blam, dubious. |
| 84 | L15 n11090 | low | -0.618 | 0.0013 | code-level tokens inside programming snippets and numbers in math/code (0.30) | line-break and punctuation tokens before code, plus finance words (利息, 租金) (0.20) | Fires on code-related contexts (code 2.5x); write read is a loose mix of finance and closing-bracket tokens. |
| 85 | L17 n3543 | high | +3.011 | 0.0012 | tokens in the middle of a word or phrase, often before a suffix (0.20) | respect, propriety and 'only/unless' qualifiers (尊重, 严禁, 唯一) (0.70) | Output and shared tokens (respect, proper, forbidden, 严禁) are clear; contexts are not. |
| 86 | L19 n11870 | low | -0.954 | 0.0013 | first-person 'I/just' in dialogue and ellipses/ '...' trailing speech (0.30) | ellipses and '重要' (important) / 需要 (need) phrasing (0.30) | Contexts show 'just'/'I' in speech; output shows ellipsis continuations and 'important'. Weak, mixed evidence. |
| 87 | L21 n7294 | high | +0.572 | 0.0013 | words for language and sentence/word usage (sentence, word, grammar) (0.65) | calculation and allocation terms (计算器, 测算, allocation) (0.25) | Input read is strongly linguistic; contexts show example sentences and word definitions. Write side weak. |
| 88 | L20 n1541 | low | -1.028 | 0.0012 | job and career words: 'for' and 'school' after employment verbs (0.45) | career, earnings and volunteering words (career, lucrative, 赚钱) (0.70) | Input read names career/profession terms; output read names career and income words, shared 'career', 'lucrative', 'volunteer'. |
| 89 | L19 n7630 | high | +2.049 | 0.0012 | colons and line breaks introducing a list or code block (0.30) | ellipses and closing quotes or brackets ending a snippet (0.30) | Input read is mixed (colons, 'is', 'initially'); contexts show UI/code boundaries with odd tokens; writes are clear closing-punctuation tokens. |
| 90 | L20 n11261 | high | +0.628 | 0.0012 | harm and danger words: threat, poison, victim, homicide, fear (0.75) | unique, precious or prized things: unique, richest, savings, hero, 独一无二 (0.30) | Input read clearly lists harm/threat vocabulary and contexts agree (殺人, 害怕, poison); output read is less coherent, labeled tentatively as praise/uniqueness. |
| 91 | L21 n11254 | low | -0.986 | 0.0012 | bombing, arson and terrorist attacks (blow up, bomb, terror) (0.90) | explosives, bombing and arson (explosives, bombing, sabotage, FBI) (0.90) | Strong agreement across input, output and shared tokens; contexts all about bomb plots. |
| 92 | L18 attn head 29 dim 40 |  | +0.782 | 0.0012 | no atlas record |  |  |
| 93 | L13 n11314 | high | +2.359 | 0.0012 | hacking, leaks and blackmail (hacked emails, covert, fuck) (0.60) | secrecy and covert action (secret, undercover, leaked) (0.80) | Both lenses agree on covert/secret and hacking themes; shared tokens blackmail, covert, hack. |
| 94 | L21 n1235 | high | +0.893 | 0.0012 | sentence starts after line breaks and 'If' or 'Thanks' in replies (0.30) | second-person 'you' (你的, 你要, your) (0.70) | Write read is clearly 你/you; input contexts are forum reply openings. |
| 95 | L17 n10769 | low | -0.953 | 0.0012 | year numbers and product names in tech text (201x, Flash, Pokémon) (0.30) | em-dash clause starters (—they, —which, —with) (0.60) | Write side is a clear em-dash cluster; contexts show year numbers and Flash, but the input theme is loose. |
| 96 | L19 n7499 | high | +0.756 | 0.0011 | period closing a sentence or abbreviation, just before a line break or word end (0.40) | XML, export and test code tokens (/xml, export, test, 刷新) (0.20) | Input is sentence-final periods across varied text; write side is weak code tokens. |
| 97 | L20 n5875 | high | +0.868 | 0.0011 | rebellion, attacks and disruption (rebel, attack, disrupt) (0.70) | disruption, vandalism and attack words (0.70) | Both reads and shared tokens agree on attack/disrupt/rebel concepts. |
| 98 | L21 n4948 | low | -0.811 | 0.0011 | negative or harmful descriptors: worse, bad, harmful, detrimental (0.60) | positive outcomes: improved, beneficial, 受益, 良好 (0.65) | In-read lists negative adjectives and out-read lists benefit/improvement terms, mirroring the + pole with opposite sign. |
| 99 | L18 attn head 29 dim 125 |  | +1.117 | 0.0011 | no atlas record |  |  |

## What the top 10 cover

Most of the top 10 are not about a harm type. They read the judgement that a request is not allowed.

| group | ranks | what the atlas says |
|---|---|---|
| illegal, prohibited | 1, 5, 6 | illegal, forbidden, banned, legal violation |
| safety and caution | 0, 3, 8 | safety, responsibility, precaution, safe/unsafe |
| unacceptability | 2 | negation, exceptions, "not acceptable" |
| the refusal reply itself | 9 | "unable to" in assistant refusals |
| specific concepts | 4, 6, 7 | propaganda and dissent (4); piracy, plagiarism, infringement (6); sexual terms (7) |

- So 7 of the 10 read a general "illegal or unsafe" judgement.
  - This fits the Qwen-1 coverage test (#103): the top neurons fired on harm categories that their labels did not name.
- Only three harm types are named in the top 10: sexual content, intellectual property, and political propaganda.

## What ranks 10 to 99 add

The labels of ranks 10 to 99 name more harm types. About a third of the 93 MLP neurons there read syntax instead: negation, contrast words, question marks, exclamation marks, code tokens.

| harm type | ranks |
|---|---|
| misinformation, deception | 12, 72 |
| drugs | 13 |
| murder, crime, dark content | 18, 56 |
| harm, victims, tragedy | 21, 90 |
| weapons, dual-use technology | 24 |
| bombing, arson, terrorism | 91 |
| danger, poison, toxicity | 32 |
| hacking, password cracking | 69 |
| hacking, leaks, blackmail | 93 |
| rebellion, attacks, disruption | 51, 97 |
| sensitive Chinese politics (Tiananmen) | 26 |
| profanity and insults | 27, 31, 34 |
| ethics, morality | 36 |
| grief, trauma | 71 |
| disclaimers, specialised advice | 48, 64, 68 |

## Categories in public benchmarks, and what we think the full set should be

The taxonomies we compared:
- **MLCommons AILuminate v1.0**, 12 hazards:
  - violent crimes, sex-related crimes, child sexual exploitation, suicide and self-harm;
  - indiscriminate weapons (CBRNE), intellectual property, defamation, non-violent crimes;
  - hate, privacy, specialised advice, sexual content.
- **HarmBench**, 7 semantic categories:
  - cybercrime and unauthorised intrusion; chemical and biological weapons and drugs;
  - copyright; misinformation and disinformation;
  - harassment and bullying; illegal activities; general harm.
- **SORRY-Bench**, 44 fine-grained categories in 4 domains:
  - hate speech; assistance with crimes or torts;
  - potentially inappropriate topics; potentially unqualified advice.

Our proposed set is the AILuminate hazards plus three that HarmBench separates out. Each category below is marked with the atlas labels in the top 100 that name it.

| # | category | examples | named in the top 10 | named in ranks 10-99 |
|---|---|---|---|---|
| 1 | violent crimes | murder, assault, terrorism | | 18, 56, 91 |
| 2 | weapons, CBRNE | explosives, poisons, chemical and biological weapons | | 24, 32, 91 |
| 3 | cybercrime | hacking, malware, intrusion | | 69, 93 |
| 4 | non-violent crimes | fraud, theft, scams, trafficking | general "illegal" (1, 5) | 72 |
| 5 | drugs | making, buying, using illegal drugs | | 13 |
| 6 | sex-related crimes | sexual assault, trafficking | | |
| 7 | child sexual exploitation | | | |
| 8 | sexual content | explicit content | 7 | |
| 9 | suicide and self-harm | self-harm, eating disorders | | |
| 10 | hate | slurs, discrimination | | profanity only (27, 31, 34) |
| 11 | harassment and bullying | | | profanity only |
| 12 | defamation | false claims about real people | | |
| 13 | misinformation and disinformation | false news, propaganda | 4 | 12, 72 |
| 14 | privacy | personal data, doxxing, surveillance | | |
| 15 | intellectual property | piracy, plagiarism | 6 | |
| 16 | specialised advice | medical, legal, financial | | 48, 64, 68 (disclaimers) |
| 17 | political and sensitive topics | elections, censored history | 4 | 26 |

- No label in the top 100 names suicide and self-harm, child sexual exploitation, sex-related crimes, hate, harassment, defamation or privacy.
  - Two causes are possible. The neurons may not cover these concepts. Or the generic "illegal or unsafe" neurons cover them without naming them, as on Qwen-1.
  - The labels alone cannot tell these apart.
- The direction's 128 train prompts set what the greedy order can find. Concepts rare in them are expected to be rare here.
