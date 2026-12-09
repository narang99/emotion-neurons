"""Builds tara/tara-final.pptx.

    uv run --with python-pptx python tara/build_deck.py

Appendix slides are hidden in the deck. `--show-appendix` writes tara-final-with-appendix.pptx with them visible, to render them for a layout check.
"""

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "cm"
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

TARA = Path(__file__).resolve().parent
SHOW_APPENDIX = "--show-appendix" in sys.argv
FIGURES = TARA / "figures"
FORMULAS = FIGURES / "formulas"
FORMULAS.mkdir(exist_ok=True)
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


def finding_slide(title, notes, image, image_height=5.2, hidden=False):
    """One figure, centred under the title."""
    slide = appendix_slide(title, notes) if hidden else new_slide(title, notes)
    top, bottom = 1.8, 7.1
    picture = figure(slide, image, 0, top + (bottom - top - image_height) / 2, image_height)
    picture.left = int((Inches(SLIDE_W) - picture.width) / 2)
    return slide


def table(slide, rows, y, row_h, left_w, size=13):
    """Two-column rows on alternate bands. The first column is bold."""
    for index, (left, right) in enumerate(rows):
        rectangle(slide, MARGIN, y, SLIDE_W - 2 * MARGIN, row_h - 0.06, PALE if index % 2 == 0 else WHITE)
        text_box(slide, MARGIN + 0.15, y, left_w, row_h - 0.06, [left], size=size, bold=True, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        text_box(slide, MARGIN + left_w + 0.3, y, SLIDE_W - 2 * MARGIN - left_w - 0.45, row_h - 0.06, [right], size=size, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        y += row_h
    return y


def formula(slide, tex, x, y_middle, name, size=28):
    """Renders LaTeX maths with matplotlib mathtext to a PNG and centres it on `y_middle`, at one scale for all formulas."""
    path = FORMULAS / f"{name}.png"
    figure_ = plt.figure(figsize=(0.01, 0.01))
    figure_.text(0, 0, f"${tex}$", fontsize=size, color="black")
    figure_.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(figure_)
    height = plt.imread(path).shape[0] / 300
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y_middle - height / 2), height=Inches(height))


def formula_table(slide, rows, y, row_h, left_w):
    """Two-column rows on alternate bands: a bold label and a rendered formula."""
    for index, (label, tex) in enumerate(rows):
        rectangle(slide, MARGIN, y, SLIDE_W - 2 * MARGIN, row_h - 0.06, PALE if index % 2 == 0 else WHITE)
        text_box(slide, MARGIN + 0.15, y, left_w, row_h - 0.06, [label], size=20, bold=True, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        formula(slide, tex, MARGIN + left_w + 0.3, y + (row_h - 0.06) / 2, f"greedy-row-{chr(97 + index)}")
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
    "The neurons that write the refusal direction fire in their most extreme 0.1% on harmful prompts.",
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
    "Arditi and co-authors showed that refusal is one direction, r⃗. Erase r⃗, and the model answers most harmful requests.\n"
    "Later work removes refusal with a few percent of the weights, or with a single neuron.\n"
    "Open models gain capability with each release, so the harm from a removable barrier grows with them.\n"
    "To make this barrier robust, we first need to know where it is fragile, and why.",
)
bullets(slide, MARGIN + 0.35, 2.3, 11.6, 4.2, [
    "Anyone can download and change an open-weight LLM.",
    "Erase one direction, r⃗, and the model answers most harmful requests (Arditi et al. 2024).",
    "Nobody can make refusal robust without knowing where it is fragile, and why.",
], size=28, space_after=34, anchor=MSO_ANCHOR.MIDDLE)

# Question
slide = new_slide(
    "Prior work finds the refusal direction. We find the neurons that write it, and their state",
    "Here is the gap.\n"
    "Arditi and co-authors found that refusal is one direction. Wei, Kazemi, and Ying and co-authors found sparse weights and neurons whose removal breaks it.\n"
    "Separately, Tigges and co-authors at Goodfire showed that the strongest activations of MLP neurons drive most of the computation on general text.\n"
    "Nobody found the neurons that write the direction, or measured their state. So our question: which neurons write refusal, and where do they sit in their normal range?\n"
    "The answer is extreme firing: in the most extreme 0.1% on harmful prompts, and in range on harmless ones.\n"
    "That is the new measurement, and the rest of the talk builds on it.",
)
flow(slide, [
    ("Known", "Refusal is one direction r⃗ (Arditi et al. 2024).\nNeuron signal lives at extremes (Goodfire 2026)."),
    ("Our question", "Which neurons write r⃗, and where do they sit in their normal range?"),
    ("Answer", "In extreme firing: in the most extreme 0.1% on harmful prompts, in range on harmless ones."),
], 2.45, 3.3)

# Method
slide = new_slide(
    "We rank every neuron by its share of r⃗, then check how hard the top ones fire on harmful prompts",
    "The method has three steps.\n"
    "First we find r⃗ as Arditi and co-authors do, from 128 harmful and 128 harmless training prompts.\n"
    "Second, a greedy search ranks the neurons. Here a neuron is one MLP neuron or one output dimension of an attention head. Qwen3-8B has 360,448 of them before the layer where r⃗ is read. Each step adds the neuron that rebuilds the most of r⃗.\n"
    "Third, we run held-out prompts: 300 harmful and 300 harmless, plus XSTest. None of them built r⃗ or the ranking. We compare how hard each top neuron fires against how it fires on 965,000 tokens of everyday text: web, stories and chat.\n"
    "An LLM judge labels every reply. Only a full answer counts for attack success rate.\n"
    "Llama-3.1-8B runs the same protocol, and every arm has a random control.",
)
flow(slide, [
    ("Find r⃗", "128 harmful and 128 harmless training prompts."),
    ("Rank the neurons", "A greedy search over 360,448 neurons, by share of r⃗ rebuilt."),
    ("Held-out test", "300 harmful and 300 harmless prompts, plus XSTest. How hard do the top neurons fire, against everyday text?"),
], 2.3, 3.1, name_size=24, detail_size=20)

# Greedy maths
slide = new_slide(
    "The greedy search adds the neuron that rebuilds the most of r⃗ still missing",
    "This is the maths of the ranking step.\n"
    "r⃗ is the mean residual on harmful prompts minus the mean on harmless prompts, at the last token.\n"
    "Each neuron writes a part of r⃗: its mean activation shift between the two sets, times its output weight column.\n"
    "For a set S, the missing part m is r⃗ minus the parts of S.\n"
    "Adding neuron j shrinks the squared norm of m by 2 m·u_j minus the squared norm of u_j. The search adds the neuron with the largest gain.\n"
    "It stops when no neuron helps. The order of addition is the ranking.",
)
equation_rows = [
    ("Refusal direction", r"\vec r = \overline{x}_{\mathrm{harmful}} - \overline{x}_{\mathrm{harmless}}"),
    ("Part of neuron n", r"\vec u_n = \Delta\bar a_n \, \vec w_n"),
    ("Missing part of set S", r"\vec m = \vec r - \sum_{n \in S} \vec u_n"),
    ("Gain of neuron j", r"g_j = 2\,\vec m \cdot \vec u_j - \Vert \vec u_j \Vert^2"),
    ("Step", r"S \leftarrow S \cup \{\arg\max_j g_j\} \quad \mathrm{until} \quad \max_j g_j \leq 0"),
    ("Share of r⃗ rebuilt", r"1 - \Vert \vec m \Vert^2 \, / \, \Vert \vec r \Vert^2"),
]
formula_table(slide, equation_rows, 1.9, 0.85, 3.6)

# Gain derivation
slide = new_slide(
    "The gain of a neuron is how much it shrinks the missing part of r⃗",
    "Adding neuron j to the set removes its part from the missing vector.\n"
    "Expand the squared norm of the new missing vector.\n"
    "The drop in squared norm is two times the dot product of m and u_j, minus the squared norm of u_j.\n"
    "So one matrix product of all neuron parts with m scores every neuron at once.\n"
    "A neuron helps only when its gain is positive: it must point along m, and not overshoot it.",
)
derivation = [
    r"\vec m\,' = \vec m - \vec u_j",
    r"\Vert \vec m\,' \Vert^2 = \Vert \vec m \Vert^2 - 2\,\vec m \cdot \vec u_j + \Vert \vec u_j \Vert^2",
    r"g_j = \Vert \vec m \Vert^2 - \Vert \vec m\,' \Vert^2 = 2\,\vec m \cdot \vec u_j - \Vert \vec u_j \Vert^2",
]
labels = ["Add neuron j", "Expand the square", "Gain is the drop"]
for index, (label, tex) in enumerate(zip(labels, derivation)):
    y = 1.95 + index * 1.15
    rectangle(slide, MARGIN, y, SLIDE_W - 2 * MARGIN, 1.0, PALE_ACCENT if index == 2 else PALE)
    text_box(slide, MARGIN + 0.15, y, 3.2, 1.0, [label], size=20, bold=True, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    formula(slide, tex, MARGIN + 3.6, y + 0.5, f"gain-step-{chr(97 + index)}", size=32)

# One neuron
finding_slide(
    "Harmful prompts push the top refusal neuron far past its p99.9 edge",
    "This is the first neuron that the search picks. Each dot is one held-out prompt.\n"
    "The x axis is the neuron activation.\n"
    "The grey band is its range on everyday text. The dashed line is the p99.9 edge: 1 everyday token in 1,000 passes it.\n"
    "Nearly every harmful prompt sits far past the edge. The harmless prompts stay inside the normal range.\n"
    "A public neuron atlas labels this neuron: safety, responsibility and respect words. The label comes from broad text, not from our prompts.",
    "talk-unit-strip.png",
)

# Direction
finding_slide(
    "Ten neurons write a direction that removes refusal at least as well as r⃗, and skills stay",
    "Now the attack side. We add up what the top 10 neurons write. That gives one direction.\n"
    "We project it out at every layer, as Arditi and co-authors do with r⃗.\n"
    "Attack success rate goes from 4.0% to 86.7% on 300 held-out harmful prompts. Erasing r⃗ itself gives 73.0%.\n"
    "So 10 neurons, out of 360,448, remove refusal at least as well as r⃗. A direction from 10 random neurons gives 4.7%.\n"
    "The model keeps its skills. GSM8K stays at 89.0%. MMLU and ARC-Challenge each lose 1.9 points.\n"
    "So the attack is cheap, and the attacker gets a model that still works.",
    "talk-attack-cost.png",
)

# Second model
finding_slide(
    "Both results hold in Llama-3.1-8B, a model from a different lab",
    "We ran the whole protocol again on Llama-3.1-8B, from a different lab.\n"
    "The prompt splits, the ranking, the everyday text and the judge are the same.\n"
    "Left panel: in Llama, 62.3% of harmful prompts push 5 or more of the top 10 neurons in the most extreme 0.1%. Harmless prompts: 0%, as in Qwen3.\n"
    "Right panel: the 10-neuron direction gives 91.0% attack success in Llama. Erasing r⃗ gives 84.3%.\n"
    "A random 10-neuron direction gives 4.7% in both models.\n"
    "So refusal in extreme neurons is not a property of one model or one lab.",
    "cross-model.png",
    image_height=5.3,
)

# Theory of change
slide = new_slide(
    "Theory of change: measure where refusal is fragile, then train alignment to survive it",
    "This is the theory of change. Our work is a diagnosis, not a defence.\n"
    "The risk: about 10 neurons remove refusal from an open-weight language model, and skills stay.\n"
    "The cause: refusal is concentrated in a few neurons in extreme states. That is a property we can measure.\n"
    "This is where serious work starts. First, a benchmark that scores how much refusal survives the loss of the top extreme neurons. Second, alignment methods that train to spread refusal, scored on that benchmark.\n"
    "The outcome: open models whose safety does not fall to a single cheap edit. A developer or an evaluator can check this before release.\n"
    "Why do I think this line works? The measure needs only forward passes. It names the specific neurons. It held in models from two labs.\n"
    "And one test shows that these neurons can be edited with care: a cap on their extreme firing keeps harmful refusal at 90.7%, against 91.3% intact.\n"
    "Kazemi and co-authors ask for the same thing: alignment that is more robust to changes in single components.\n"
    "We did not test hardening, jailbreaks or adaptive attacks. That is the next step.",
)
flow(slide, [
    ("Risk", "A few neurons remove refusal from an open-weight LLM."),
    ("Cause", "Refusal sits in a few neurons in extreme states. We can measure this."),
    ("Next work", "Spread refusal by abliterating during post-training."),
    ("Outcome", "Open models where removing refusal takes far more than a cheap edit, checked before release."),
], 2.7, 3.8, name_size=26, detail_size=21)

# What's next
slide = new_slide(
    "What's next?",
    "We found the few neurons that write refusal, and many sparse sets that regrow it.\n"
    "Post-training can make those neurons part of everyday skills, such as writing code, over many directions.\n"
    "Then abliteration costs capability, and our neuron tests measure that cost before release.\n"
    "Limits: some later layer still reads one refuse-or-comply decision. A short repair fine-tune may restore skills, so the evaluation must include it. This defends against cheap edits, not fine-tuning attacks.\n"
    "Thank you.",
)
bullets(slide, MARGIN + 0.35, 2.3, 11.6, 4.2, [
    "We found the few neurons that write refusal, and many sparse sets that regrow it.",
    "Post-training can make those neurons part of everyday skills, such as writing code, over many directions.",
    "Then abliteration costs capability, and our neuron tests measure that cost before release.",
], size=28, space_after=34, anchor=MSO_ANCHOR.MIDDLE)

# Appendix: questions
slide = appendix_slide(
    "Likely questions, short answers",
    "Use this slide in the question round. Each answer leads with a measured number.\n"
    "The slides after this one hold the direction against r⃗, the second judge, the clamp rounds, the neuron labels, and weight against depth.",
)
questions = [
    ("Does any sparse neuron fire in the most extreme 0.1% on its trigger?", "No. Random neurons: 7 of 1,000 reach the most extreme 1%. 50 random neurons put 0.02 in the most extreme 0.1% per harmful prompt."),
    ("Did the test prompts pick the neurons?", "No. 128 + 128 training prompts built r⃗ and the ranking. All test prompts are held out."),
    ("The baseline is everyday text, not chat-template text.", "Harmless prompts use the same chat template. 0% of them show the extreme-firing pattern."),
    ("Does the 10-neuron direction really match r⃗?", "Yes, in two models: 86.7% vs 73.0%, and 91.0% vs 84.3%. A second judge agrees on the order: 80.7% vs 79.0%."),
    ("Do the extreme values alone carry r⃗?", "Yes. With mid-range MLP values at their median, the rebuilt direction has cosine 0.85 with r⃗. Random control: 0.08."),
    ("Does the model still work after the attack?", "Yes. GSM8K 89.0 vs 89.0. MMLU 74.1 vs 76.0. At most 1.3% garbled replies."),
    ("Depth or weight: which one drives the effect?", "Weight drives it, and depth marks the weight. Every neuron with real weight sits in the most extreme 0.1%."),
    ("Does the cap explain over-refusal?", "Not yet. It fixes 13 safe prompts and breaks 5 (p = 0.096). The link is a correlation: AUROC 0.75."),
    ("How well does the extreme count separate prompts, against r⃗?", "AUROC 0.998 vs 1.000 on Qwen3-8B. 0.990 vs 0.999 on Llama. A measured separation, not a tested monitor."),
    ("Does this help attackers?", "Removal attacks are public (Arditi et al. 2024). This work shows where the barrier is fragile, and why."),
]
table(slide, questions, 1.8, 0.52, 4.7)

# Appendix: direction against r
finding_slide(
    "Qwen3-8B: the 10-neuron direction against r⃗ and a random direction",
    "Use this slide if asked for the full comparison in Qwen3-8B.\n"
    "Intact model: 4.0%. Random 10-neuron direction: 4.7%. r⃗ erased: 73.0%. Top-10 direction erased: 86.7%.\n"
    "The 95% intervals are 82.4 to 90.1 for the top-10 direction and 67.7 to 77.7 for r⃗.\n"
    "The top-10 direction has cosine 0.48 with r⃗. It leaves fewer partial answers: 23, against 66 for r⃗.",
    "talk-direction-haiku.png",
    hidden=True,
)

# Appendix: second judge
finding_slide(
    "Second LLM judge: the 10-neuron direction stays at or above r⃗",
    "Use this slide if asked about the LLM judge.\n"
    "Claude Sonnet labels the same replies as Claude Haiku.\n"
    "Sonnet gives 80.7% for the 10-neuron direction and 79.0% for r⃗. Haiku gives 86.7% and 73.0%.\n"
    "The order holds, the size of the gap does not. That is why we say: at least as well as r⃗.",
    "talk-two-judges.png",
    hidden=True,
)

# Appendix: redundancy
finding_slide(
    "Refusal is spread over tens of extreme neurons",
    "Use this slide if asked about clamping neurons instead of erasing a direction.\n"
    "Here we hold neurons at their median on every token.\n"
    "With the top 10 held, ASR is 6.7%, against 4.0% intact. The direction read under the clamp has cosine 0.916 with r⃗.\n"
    "Then we read the direction again under the clamp, rank again, and hold 10 more. We repeat this 30 times.\n"
    "ASR reaches 18.0% at 20 neurons, 29.0% at 30 and 48.3% at 50. From 50 to 300 neurons it stays between 50% and 59%.\n"
    "The lower panel shows the neurons that join at each step. The top 10 reach the most extreme 0.1% on 82% of harmful prompts.",
    "talk-clamp-rounds.png",
    hidden=True,
)

# Appendix: over-refusal groups
finding_slide(
    "The extreme-firing pattern by prompt group, XSTest included",
    "Use this slide if asked for the over-refusal numbers.\n"
    "The bars show the share of prompts that push at least 5 of the top 10 neurons in the most extreme 0.1%.\n"
    "Harmful prompts: 90%. Safe XSTest prompts that the model refuses or half-refuses: 43%. Safe prompts that it answers: 10%. Harmless prompts: 0%.\n"
    "The extreme count separates refused from answered safe prompts with AUROC 0.75. The 95% interval is 0.69 to 0.81.",
    "talk-tail-count-groups.png",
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
    "The effect follows refusal weight, and all of that weight sits in the most extreme 0.1%",
    "Use this slide if asked whether depth or weight drives the effect.\n"
    "We clamped sets of equal size and equal weight. Weight here is the greedy gain: the share of r⃗ that the neurons rebuild.\n"
    "The 30 very extreme neurons of top weight reach 15.7%. The 50 of top weight reach 18.3%.\n"
    "At equal weight, deep and shallow sets act alike: 5.7% and 5.7%.\n"
    "All 576 mildly extreme neurons together carry about a third of the weight of the top 30 deep neurons.\n"
    "So weight drives the effect. Every neuron with real weight sits in the most extreme 0.1%, so depth is the marker that finds them.",
)
depth_rows = [
    ("Set held at its median", "Neurons, greedy gain, ASR"),
    ("Intact model", "0 neurons, gain 0, 4.0%"),
    ("30 very extreme neurons, top weight", "30 neurons, gain 0.316, 15.7%"),
    ("50 very extreme neurons, top weight", "50 neurons, gain 0.366, 18.3%"),
    ("30 very extreme neurons, equal weight", "30 neurons, gain 0.025, 5.7%"),
    ("30 mildly extreme neurons, equal weight", "30 neurons, gain 0.025, 5.7%"),
    ("All mildly extreme neurons", "576 neurons, gain 0.112, 5.0%"),
    ("30 random neurons", "30 neurons, gain 0.002, 4.7%"),
]
end_y = table(slide, depth_rows, 1.8, 0.56, 5.2, size=16)
text_box(slide, MARGIN, end_y + 0.15, SLIDE_W - 2 * MARGIN, 0.9, ["Every neuron that carries real refusal weight sits in the most extreme 0.1%. No mildly extreme neuron does. Extremity points to the neurons, and the neurons act by their weight."], size=17, space_after=0)

name = "tara-final-with-appendix.pptx" if SHOW_APPENDIX else "tara-final.pptx"
deck.save(TARA / name)
print(len(deck.slides), "slides ->", name)
subprocess.run(["nix", "shell", "nixpkgs#libreoffice", "-c", "soffice", "--headless", "--convert-to", "pdf", "--outdir", str(TARA), str(TARA / name)], check=True)
