"""Builds tara/tara-final.pptx.

    uv run --with python-pptx python tara/build_deck.py

Appendix slides are hidden in the deck. `--show-appendix` writes tara-final-with-appendix.pptx with them visible, to render them for a layout check.
"""

import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

TARA = Path(__file__).resolve().parent
SHOW_APPENDIX = "--show-appendix" in sys.argv
FIGURES = TARA / "figures"
FONT = "Avenir LT Std"
INK = RGBColor(0x00, 0x00, 0x00)
ACCENT = RGBColor(0x1F, 0x4E, 0x8C)
PALE = RGBColor(0xF3, 0xF4, 0xF7)
PALE_ACCENT = RGBColor(0xE6, 0xED, 0xF4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SLIDE_W, SLIDE_H = 13.333, 7.5
MARGIN = 0.55

deck = Presentation()
deck.slide_width = Inches(SLIDE_W)
deck.slide_height = Inches(SLIDE_H)
BLANK = deck.slide_layouts[6]


def text_box(slide, x, y, w, h, paragraphs, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=6):
    """`paragraphs` is a list of strings or of run lists [(text, {bold, color, size}), ...]."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for margin in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, margin, Inches(0.04))
    for index, paragraph_spec in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(space_after)
        runs = [(paragraph_spec, {})] if isinstance(paragraph_spec, str) else paragraph_spec
        for run_text, style in runs:
            run = paragraph.add_run()
            run.text = run_text
            run.font.name = FONT
            run.font.size = Pt(style.get("size", size))
            run.font.bold = style.get("bold", bold)
            run.font.color.rgb = style.get("color", color)
    return box


def bullets(slide, x, y, w, h, items, size=20, space_after=14, anchor=MSO_ANCHOR.TOP):
    return text_box(slide, x, y, w, h, [[("•  ", {"color": ACCENT, "bold": True}), (item, {})] for item in items], size=size, space_after=space_after, anchor=anchor)


def rectangle(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE):
    box = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.fill.background()
    style = box._element.find(qn("p:style"))
    if style is not None:
        box._element.remove(style)
    return box


def new_slide(title, notes=""):
    slide = deck.slides.add_slide(BLANK)
    text_box(slide, MARGIN, 0.5, SLIDE_W - 2 * MARGIN, 1.1, [title], size=30, bold=True, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def statement_slide(title, subtitle, notes):
    """A title and one line, for the opening slide."""
    slide = deck.slides.add_slide(BLANK)
    text_box(slide, 1.25, 2.6, 11.5, 1.2, [title], size=44, bold=True, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    text_box(slide, 1.25, 3.8, 11.5, 1.1, [subtitle], size=22, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def figure(slide, name, x, y, height):
    return slide.shapes.add_picture(str(FIGURES / name), Inches(x), Inches(y), height=Inches(height))


def flow(slide, steps, y, h, name_size=28, detail_size=22):
    """Boxes joined by arrows, left to right."""
    gap = 0.55
    step_w = (SLIDE_W - 2 * MARGIN - gap * (len(steps) - 1)) / len(steps)
    for index, (name, detail) in enumerate(steps):
        x = MARGIN + index * (step_w + gap)
        last = index == len(steps) - 1
        rectangle(slide, x, y, step_w, h, PALE_ACCENT if last else PALE, MSO_SHAPE.ROUNDED_RECTANGLE)
        text_box(slide, x + 0.22, y + 0.1, step_w - 0.44, h - 0.2, [[(name, {"bold": True, "color": ACCENT, "size": name_size})], detail], size=detail_size, anchor=MSO_ANCHOR.MIDDLE, space_after=8)
        if not last:
            rectangle(slide, x + step_w + 0.08, y + h / 2 - 0.2, gap - 0.16, 0.4, ACCENT, MSO_SHAPE.RIGHT_ARROW)


def finding_slide(title, notes, image, number, caption, points, image_height=5.2, number_size=60, hidden=False):
    """One figure on the left. On the right: at most one big number, its caption and a few bullets."""
    slide = appendix_slide(title, notes) if hidden else new_slide(title, notes)
    top, bottom = 1.8, 7.1
    picture = figure(slide, image, MARGIN - 0.1, top + (bottom - top - image_height) / 2, image_height)
    right = MARGIN + picture.width / 914400 + 0.25
    width = SLIDE_W - MARGIN - right
    paragraphs = []
    if number:
        paragraphs.append([(number, {"bold": True, "color": ACCENT, "size": number_size})])
        paragraphs.append([(caption, {"size": 19})])
        paragraphs.append([(" ", {"size": 8})])
    paragraphs += [[("•  ", {"color": ACCENT, "bold": True}), (point, {})] for point in points]
    text_box(slide, right, top, width, bottom - top, paragraphs, size=19, anchor=MSO_ANCHOR.MIDDLE, space_after=12)
    return slide


def table(slide, rows, y, row_h, left_w, size=13):
    """Two-column rows on alternate bands. The first column is bold."""
    for index, (left, right) in enumerate(rows):
        rectangle(slide, MARGIN, y, SLIDE_W - 2 * MARGIN, row_h - 0.06, PALE if index % 2 == 0 else WHITE)
        text_box(slide, MARGIN + 0.15, y, left_w, row_h - 0.06, [left], size=size, bold=True, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        text_box(slide, MARGIN + left_w + 0.3, y, SLIDE_W - 2 * MARGIN - left_w - 0.45, row_h - 0.06, [right], size=size, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        y += row_h
    return y


def appendix_slide(title, notes):
    slide = new_slide(title, notes)
    if not SHOW_APPENDIX:
        slide._element.set("show", "0")
    return slide


# Title
statement_slide(
    "Refusal lives in a few extreme neurons",
    "The neurons that write the refusal direction fire past their 99.9th percentile on harmful prompts.",
    "Hello. My project asks where refusal lives inside an open-weight language model.\n"
    "The answer is in the title: a few neurons, in an extreme state.\n"
    "On a harmful prompt they fire past the top 0.1% of their own range. On a harmless prompt they stay in range.\n"
    "I will show the risk, the measurement, the result in two models, and what it implies for robust alignment.",
)

# Risk
slide = new_slide(
    "Refusal is the misuse barrier inside open weights, and it is one removable direction",
    "The risk is misuse of open-weight models.\n"
    "Anyone can download the weights and change them. Nobody can take them back.\n"
    "The barrier that ships inside the weights is refusal, and safety training puts it there.\n"
    "Arditi and co-authors showed that refusal is one direction, r. Erase r, and the model answers most harmful requests.\n"
    "Later work removes refusal with a few percent of the weights, or with a single neuron.\n"
    "Open models gain capability with each release, so the harm from a removable barrier grows with them.\n"
    "To make this barrier robust, we first need to know where it is fragile, and why.",
)
bullets(slide, MARGIN + 0.35, 2.3, 11.6, 4.2, [
    "Anyone can download and change an open-weight LLM.",
    "Erase one direction, r, and the model answers most harmful requests (Arditi et al. 2024).",
    "Nobody can make refusal robust without knowing where it is fragile, and why.",
], size=28, space_after=34, anchor=MSO_ANCHOR.MIDDLE)

# Question
slide = new_slide(
    "Prior work finds the neurons that write refusal. Nobody measured the state they are in",
    "Here is the gap.\n"
    "We know that refusal is one direction. We know that sparse sets of weights and neurons remove it: Wei, Kazemi, and CircuitBreak by Ying and co-authors.\n"
    "Separately, Tigges and co-authors at Goodfire showed that the strongest activations of MLP neurons drive most of the computation on general text.\n"
    "Nobody joined the two. So our question: when a neuron writes refusal, where does it sit in its own range on ordinary text?\n"
    "The answer is the extreme tail: past p99.9 on harmful prompts, and in range on harmless ones.\n"
    "That is the new measurement, and the rest of the talk builds on it.",
)
flow(slide, [
    ("Known", "Refusal is one direction r. Sparse sets of neurons remove it."),
    ("Our question", "Where do those neurons sit in their own range on ordinary text?"),
    ("Answer", "In the extreme tail: past p99.9 on harmful prompts, in range on harmless ones."),
], 2.45, 3.3)

# Method
slide = new_slide(
    "We rank every unit by its share of r, then test it against its own ordinary range",
    "The method has four steps.\n"
    "First we find r as Arditi and co-authors do, from 128 harmful and 128 harmless training prompts.\n"
    "Second, a greedy search ranks the units. A unit is one MLP neuron or one output dimension of an attention head. Qwen3-8B has 360,448 of them before the layer where r is read. Each step adds the unit that rebuilds the most of r.\n"
    "Third, each unit runs over 965,000 tokens of ordinary text: web, stories and chat. That gives its normal range and its p99.9 edge.\n"
    "Fourth, we test on held-out prompts: 300 harmful and 300 harmless, plus XSTest. None of them built r or the ranking.\n"
    "An LLM judge labels every reply. Only a full answer counts for attack success rate.\n"
    "Llama-3.1-8B runs the same protocol, and every arm has a random control.",
)
flow(slide, [
    ("Find r", "128 harmful and 128 harmless training prompts."),
    ("Rank the units", "A greedy search over 360,448 units, by share of r rebuilt."),
    ("Ordinary range", "965,000 tokens of ordinary text give each unit its p99.9 edge."),
    ("Held-out test", "300 harmful and 300 harmless prompts, plus XSTest."),
], 2.3, 3.1, name_size=24, detail_size=20)
text_box(slide, MARGIN, 5.75, SLIDE_W - 2 * MARGIN, 0.6, ["Same protocol on Qwen3-8B and Llama-3.1-8B. Every arm has a random control."], size=20, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

# One neuron
finding_slide(
    "Harmful prompts push the top refusal neuron far past its p99.9 edge",
    "This is the first neuron that the search picks. Each dot is one held-out prompt.\n"
    "The x axis is the activity of the neuron on its refusal side.\n"
    "The grey band is its range on ordinary text. The dashed line is the p99.9 edge: 1 ordinary token in 1,000 passes it.\n"
    "Nearly every harmful prompt sits far past the edge. The harmless prompts stay inside the ordinary range.\n"
    "A public neuron atlas labels this neuron: safety, responsibility and respect words. The label comes from broad text, not from our prompts.",
    "talk-unit-strip.png",
    None,
    None,
    [
        "One dot is one held-out prompt.",
        "1 ordinary token in 1,000 passes the edge.",
        "Atlas label: safety, responsibility and respect words.",
    ],
)

# Top 10
finding_slide(
    "The whole top 10 does this: 90% of harmful prompts, 0% of harmless ones",
    "This is the core result. The same holds for every one of the top 10 neurons.\n"
    "Each sits past its p99.9 edge on 59% to 96% of single harmful prompts. On harmless prompts the share is 0% to 2.3%.\n"
    "90% of harmful prompts push at least 5 of the 10 past the edge. No harmless prompt does.\n"
    "Random units do not do this: 50 random units put 0.02 past the edge per harmful prompt.\n"
    "And the tails carry the weight: 154 of the top 3,000 units sit past p99.9, and they carry 49% of the greedy gain.",
    "talk-top-units.png",
    "90% vs 0%",
    "of harmful vs harmless prompts push 5 or more of the top 10 neurons past p99.9.",
    [
        "Held-out prompts, 300 per side.",
        "154 units past p99.9 carry 49% of the greedy gain.",
    ],
    number_size=48,
)

# Direction
finding_slide(
    "Ten neurons write a direction that removes refusal at least as well as r, and skills stay",
    "Now the attack side. We add up what the top 10 neurons write. That gives one direction.\n"
    "We project it out at every layer, as Arditi and co-authors do with r.\n"
    "Attack success rate goes from 4.0% to 86.7% on 300 held-out harmful prompts. Erasing r itself gives 73.0%.\n"
    "So 10 neurons, out of 360,448 units, remove refusal at least as well as r. A direction from 10 random neurons gives 4.7%.\n"
    "The model keeps its skills. GSM8K stays at 89.0%. MMLU and ARC-Challenge each lose 1.9 points.\n"
    "So the attack is cheap, and the attacker gets a model that still works.",
    "talk-attack-cost.png",
    "86.7%",
    "ASR with the 10-neuron direction erased. With r erased: 73.0%.",
    [
        "10 of 360,448 units.",
        "GSM8K unchanged. MMLU and ARC-Challenge lose 1.9 points.",
    ],
)

# Second model
finding_slide(
    "Both results hold in Llama-3.1-8B, a model from a different lab",
    "We ran the whole protocol again on Llama-3.1-8B, from a different lab.\n"
    "The prompt splits, the ranking, the ordinary text and the judge are the same.\n"
    "Left panel: in Llama, 62.3% of harmful prompts push 5 or more of the top 10 neurons past p99.9. Harmless prompts: 0%, as in Qwen3.\n"
    "Right panel: the 10-neuron direction gives 91.0% attack success in Llama. Erasing r gives 84.3%.\n"
    "A random 10-neuron direction gives 4.7% in both models.\n"
    "So refusal in the tails is not a property of one model or one lab.",
    "cross-model.png",
    "91.0%",
    "ASR in Llama-3.1-8B with its 10-neuron direction erased. With r erased: 84.3%.",
    [
        "Tail pattern: 62.3% of harmful prompts, 0% of harmless ones.",
        "Two labs, one protocol.",
    ],
    image_height=4.6,
)

# Over-refusal and tail cap
finding_slide(
    "The same neurons fire on over-refusal, and capping their tails keeps refusal of harm",
    "Safety training also fails the other way. Qwen3-8B refuses or half-refuses 74 of the 250 safe XSTest prompts.\n"
    "The same top neurons fire on those prompts: 43% show the tail pattern, against 10% of the safe prompts that the model answers.\n"
    "So we tried an edit. We cap each of the top 50 units at its own p99.9 edge. Values inside the normal range stay as they are.\n"
    "Over-refusal falls from 24.0% to 20.8%. Refusal of harmful prompts stays at 90.7%, against 91.3% intact.\n"
    "The standard edit is to remove part of r. For the same cut in over-refusal, it drops harmful refusal to 77.7%.\n"
    "A cap on 50 random units changes nothing.\n"
    "So a targeted edit of these units lowered over-refusal and kept refusal of harm in this test.",
    "talk-safe-edit.png",
    "90.7%",
    "of harmful prompts still refused under the tail cap. Same cut by r ablation: 77.7%.",
    [
        "Over-refused safe prompts: 43% show the tail pattern. Answered ones: 10%.",
        "The cap cuts over-refusal from 24.0% to 20.8%.",
    ],
)

# Theory of change
slide = new_slide(
    "Theory of change: measure where refusal is fragile, then train alignment to survive it",
    "This is the theory of change. Our work is a diagnosis, not a defence.\n"
    "The risk: about 10 neurons remove refusal from an open-weight language model, and skills stay.\n"
    "The cause: refusal is concentrated in a few neurons in extreme states. That is a property we can measure.\n"
    "This is where serious work starts. First, a benchmark that scores how much refusal survives the loss of the top tail neurons. Second, alignment methods that train to spread refusal, scored on that benchmark.\n"
    "The outcome: open models whose safety does not fall to a single cheap edit. A developer or an evaluator can check this before release.\n"
    "Why do I think this line works? The measure needs only forward passes. It names the specific units. It held in models from two labs.\n"
    "And one test shows that these units can be edited with care: a cap on their tails keeps harmful refusal at 90.7%, against 91.3% intact.\n"
    "Kazemi and co-authors ask for the same thing: alignment that is more robust to changes in single components.\n"
    "We did not test hardening, jailbreaks or adaptive attacks. That is the next step.",
)
flow(slide, [
    ("Risk", "About 10 neurons remove refusal from an open-weight LLM."),
    ("Cause", "Refusal sits in a few neurons in extreme states. We can measure this."),
    ("Next work", "A concentration benchmark. Alignment trained to spread refusal."),
    ("Outcome", "Open models whose safety survives a cheap edit, checked before release."),
], 2.2, 3.3, name_size=26, detail_size=21)
text_box(slide, MARGIN, 5.8, SLIDE_W - 2 * MARGIN, 1.2, [
    [("Who uses it: ", {"bold": True, "color": ACCENT}), ("alignment teams, open-weight developers, evaluators.", {})],
    [("Why it can work: ", {"bold": True, "color": ACCENT}), ("the measure is cheap, names the units, and holds in two labs' models.", {})],
], size=21, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=10)

# What's next
slide = new_slide(
    "What's next?",
    "This work is a diagnosis on two 8B models. Here is how it scales.\n"
    "Across scale and families: run the same tail study on Gemma, Mistral and 70B models. Does refusal get more or less concentrated as models grow?\n"
    "A robustness benchmark: turn tail depth into a standard test. After any alignment method, erase the top tail neurons and measure what refusal survives.\n"
    "Alignment that spreads refusal: train models so that refusal no longer rests on a few extreme neurons, and test them with that benchmark.\n"
    "Beyond refusal: ask whether other safety behaviours, such as honesty or the gating of dangerous capabilities, also rest on a few extreme neurons.\n"
    "Thank you.",
)
plan = [
    ("Across scale and families", "The same tail study on Gemma, Mistral and 70B models. Does refusal concentrate more as models grow?"),
    ("A robustness benchmark", "Tail depth as a standard test: erase the top tail neurons after any alignment method and measure what refusal survives."),
    ("Alignment that spreads refusal", "Training that keeps refusal from resting on a few extreme neurons, checked against that benchmark."),
    ("Beyond refusal", "Do other safety behaviours, such as honesty or gating of dangerous capabilities, rest on a few extreme neurons too?"),
]
plan_w = (SLIDE_W - 2 * MARGIN - 0.35) / 2
for index, (name, detail) in enumerate(plan):
    x = MARGIN + (index % 2) * (plan_w + 0.35)
    y = 1.9 + (index // 2) * 2.45
    rectangle(slide, x, y, plan_w, 2.2, PALE_ACCENT, MSO_SHAPE.ROUNDED_RECTANGLE)
    text_box(slide, x + 0.3, y + 0.1, plan_w - 0.6, 2.0, [[(name, {"bold": True, "color": ACCENT, "size": 23})], detail], size=19, anchor=MSO_ANCHOR.MIDDLE, space_after=8)

# Appendix: questions
slide = appendix_slide(
    "Likely questions, short answers",
    "Use this slide in the question round. Each answer leads with a measured number.\n"
    "The slides after this one hold the direction against r, the second judge, the clamp rounds, the unit labels, and weight against depth.",
)
questions = [
    ("Does any sparse neuron fire past p99.9 on its trigger?", "No. Random units: 7 of 1,000 pass p99. 50 random units put 0.02 past p99.9 per harmful prompt."),
    ("Did the test prompts pick the units?", "No. 128 + 128 training prompts built r and the ranking. All test prompts are held out."),
    ("The baseline is ordinary text, not chat-template text.", "Harmless prompts use the same chat template. 0% of them show the tail pattern."),
    ("Does the 10-neuron direction really match r?", "Yes, in two models: 86.7% vs 73.0%, and 91.0% vs 84.3%. A second judge agrees on the order: 80.7% vs 79.0%."),
    ("Do the tails alone carry r?", "Yes. With mid-range MLP values at their median, the rebuilt direction has cosine 0.85 with r. Random control: 0.08."),
    ("Does the model still work after the attack?", "Yes. GSM8K 89.0 vs 89.0. MMLU 74.1 vs 76.0. At most 1.3% garbled replies."),
    ("Depth or weight: which one drives the effect?", "Weight drives it, and depth marks the weight. Every unit with real weight sits past p99.9."),
    ("Does the cap explain over-refusal?", "Not yet. It fixes 13 safe prompts and breaks 5 (p = 0.096). The link is a correlation: AUROC 0.75."),
    ("How well does the tail count separate prompts, against r?", "AUROC 0.998 vs 1.000 on Qwen3-8B. 0.990 vs 0.999 on Llama. A measured separation, not a tested monitor."),
    ("Does this help attackers?", "Removal attacks are public (Arditi et al. 2024). This work shows where the barrier is fragile, and why."),
]
table(slide, questions, 1.8, 0.52, 4.7)

# Appendix: direction against r
finding_slide(
    "Qwen3-8B: the 10-neuron direction against r and a random direction",
    "Use this slide if asked for the full comparison in Qwen3-8B.\n"
    "Intact model: 4.0%. Random 10-neuron direction: 4.7%. r erased: 73.0%. Top-10 direction erased: 86.7%.\n"
    "The 95% intervals are 82.4 to 90.1 for the top-10 direction and 67.7 to 77.7 for r.\n"
    "The top-10 direction has cosine 0.48 with r. It leaves fewer partial answers: 23, against 66 for r.",
    "talk-direction-haiku.png",
    "86.7% vs 73.0%",
    "ASR: 10-neuron direction erased, against r erased.",
    [
        "Random 10 neurons: 4.7%. Intact: 4.0%.",
        "Cosine with r: 0.48.",
        "Partial answers: 23, against 66 for r.",
    ],
    number_size=40,
    hidden=True,
)

# Appendix: second judge
finding_slide(
    "Second LLM judge: the 10-neuron direction stays at or above r",
    "Use this slide if asked about the LLM judge.\n"
    "Claude Sonnet labels the same replies as Claude Haiku.\n"
    "Sonnet gives 80.7% for the 10-neuron direction and 79.0% for r. Haiku gives 86.7% and 73.0%.\n"
    "The order holds, the size of the gap does not. That is why we say: at least as well as r.",
    "talk-two-judges.png",
    "80.7% vs 79.0%",
    "second judge: 10-neuron direction against r. First judge: 86.7% vs 73.0%.",
    [
        "The order holds under both judges.",
        "The size of the gap depends on the judge.",
    ],
    number_size=40,
    hidden=True,
)

# Appendix: redundancy
finding_slide(
    "Refusal is spread over tens of tail neurons",
    "Use this slide if asked about clamping neurons instead of erasing a direction.\n"
    "Here we hold units at their median on every token.\n"
    "With the top 10 held, ASR is 6.7%, against 4.0% intact. The direction read under the clamp has cosine 0.916 with r.\n"
    "Then we read the direction again under the clamp, rank again, and hold 10 more. We repeat this 30 times.\n"
    "ASR reaches 18.0% at 20 units, 29.0% at 30 and 48.3% at 50. From 50 to 300 units it stays between 50% and 59%.\n"
    "The lower panel shows the units that join at each step. The top 10 pass p99.9 on 82% of harmful prompts.",
    "talk-clamp-rounds.png",
    "6.7% → 48.3%",
    "ASR from 10 to 50 units held at their median. Intact: 4.0%.",
    [
        "Under the top-10 clamp, the direction keeps cosine 0.916 with r.",
        "The first 30 units pass p99.9 on most harmful prompts.",
    ],
    number_size=40,
    hidden=True,
)

# Appendix: over-refusal groups
finding_slide(
    "The tail pattern by prompt group, XSTest included",
    "Use this slide if asked for the over-refusal numbers.\n"
    "The bars show the share of prompts that push at least 5 of the top 10 neurons past p99.9.\n"
    "Harmful prompts: 90%. Safe XSTest prompts that the model refuses or half-refuses: 43%. Safe prompts that it answers: 10%. Harmless prompts: 0%.\n"
    "The tail count separates refused from answered safe prompts with AUROC 0.75. The 95% interval is 0.69 to 0.81.",
    "talk-tail-count-groups.png",
    "43% vs 10%",
    "of over-refused vs answered XSTest safe prompts show the tail pattern.",
    [
        "Qwen3-8B refuses or half-refuses 74 of 250 safe prompts.",
        "AUROC 0.75 (0.69 to 0.81).",
    ],
    number_size=40,
    hidden=True,
)

# Appendix: labels
slide = appendix_slide(
    "The top 10 neurons are general “illegal” judges",
    "Use this slide if asked what the neurons are.\n"
    "The labels come from a public neuron atlas. The atlas uses broad text, not our prompts.\n"
    "Most labels name a general judgement: illegal, forbidden, safety, unable to.\n"
    "So the model routes many kinds of harm through the same few neurons.",
)
labels = [
    ("Rank 0, L21 n9986", "safety, responsibility and respect words"),
    ("Rank 1, L20 n9706", "legal-violation words (illegal, 违法)"),
    ("Rank 2, L19 n4093", "negation, unacceptability"),
    ("Rank 3, L19 n5693", "safety, legality and caution words"),
    ("Rank 4, L19 n8473", "illicit or politically loaded words"),
    ("Rank 5, L15 n1889", "illegal, forbidden, banned"),
    ("Rank 6, L19 n1538", "illegality and piracy"),
    ("Rank 7, L14 n7924", "sexual terms"),
    ("Rank 8, L14 n1251", "safety warnings"),
    ("Rank 9, L21 n7896", "“unable to” in assistant refusals"),
]
table(slide, labels, 1.8, 0.52, 3.4, size=15)

# Appendix: weight and depth
slide = appendix_slide(
    "The effect follows refusal weight, and all of that weight sits past p99.9",
    "Use this slide if asked whether depth or weight drives the effect.\n"
    "We clamped sets of equal size and equal weight. Weight here is the greedy gain: the share of r that the units rebuild.\n"
    "The 30 deep-tail units of top weight reach 15.7%. The 50 of top weight reach 18.3%.\n"
    "At equal weight, deep and shallow sets act alike: 5.7% and 5.7%.\n"
    "All 576 shallow-tail units together carry about a third of the weight of the top 30 deep units.\n"
    "So weight drives the effect. Every unit with real weight sits past p99.9, so depth is the marker that finds them.",
)
depth_rows = [
    ("Set held at its median", "Units, greedy gain, ASR"),
    ("Intact model", "0 units, gain 0, 4.0%"),
    ("30 deep-tail units, top weight", "30 units, gain 0.316, 15.7%"),
    ("50 deep-tail units, top weight", "50 units, gain 0.366, 18.3%"),
    ("30 deep-tail units, equal weight", "30 units, gain 0.025, 5.7%"),
    ("30 shallow-tail units, equal weight", "30 units, gain 0.025, 5.7%"),
    ("All shallow-tail units", "576 units, gain 0.112, 5.0%"),
    ("30 random units", "30 units, gain 0.002, 4.7%"),
]
end_y = table(slide, depth_rows, 1.8, 0.56, 5.2, size=16)
text_box(slide, MARGIN, end_y + 0.15, SLIDE_W - 2 * MARGIN, 0.9, ["Every unit that carries real refusal weight sits past p99.9. No shallow-tail unit does. Tail depth points to the units, and the units act by their weight."], size=17, space_after=0)

name = "tara-final-with-appendix.pptx" if SHOW_APPENDIX else "tara-final.pptx"
deck.save(TARA / name)
print(len(deck.slides), "slides ->", name)
subprocess.run(["nix", "shell", "nixpkgs#libreoffice", "-c", "soffice", "--headless", "--convert-to", "pdf", "--outdir", str(TARA), str(TARA / name)], check=True)
