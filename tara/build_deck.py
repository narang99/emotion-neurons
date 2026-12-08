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


def bullets(slide, x, y, w, h, items, size=17, space_after=9):
    return text_box(slide, x, y, w, h, [[("•  ", {"color": ACCENT, "bold": True}), (item, {})] for item in items], size=size, space_after=space_after)


def rectangle(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE):
    box = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.fill.background()
    style = box._element.find(qn("p:style"))
    if style is not None:
        box._element.remove(style)
    return box


def new_slide(title, tag, source="", notes=""):
    slide = deck.slides.add_slide(BLANK)
    rectangle(slide, MARGIN, 0.5, 0.09, 0.95, ACCENT)
    text_box(slide, MARGIN + 0.22, 0.42, SLIDE_W - 2 * MARGIN - 0.3, 1.1, [title], size=28, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def figure(slide, name, x, y, height):
    return slide.shapes.add_picture(str(FIGURES / name), Inches(x), Inches(y), height=Inches(height))


def big_number(slide, x, y, w, number, caption, size=60):
    text_box(slide, x, y, w, 1.05, [number], size=size, bold=True, color=ACCENT, anchor=MSO_ANCHOR.BOTTOM, space_after=0)
    text_box(slide, x, y + 1.05, w, 1.2, [caption], size=16, color=INK, space_after=0)


def finding_slide(title, tag, source, notes, image, number, caption, points, image_height=5.25, number_size=60):
    slide = new_slide(title, tag, source, notes)
    picture = figure(slide, image, MARGIN - 0.1, 1.6, image_height)
    right = MARGIN + picture.width / 914400 + 0.15
    width = SLIDE_W - MARGIN - right
    big_number(slide, right, 1.5, width, number, caption, number_size)
    bullets(slide, right, 3.85, width, 3.0, points, size=16)
    return slide


def appendix_slide(title, source, notes):
    slide = new_slide(title, "Appendix: for questions only", source, notes)
    if not SHOW_APPENDIX:
        slide._element.set("show", "0")
    return slide


# Title
slide = deck.slides.add_slide(BLANK)
rectangle(slide, 0, 0, SLIDE_W, 0.18, ACCENT)
text_box(slide, 0.8, 0.85, 11.7, 1.2, ["Refusal lives in the tails"], size=60, bold=True, anchor=MSO_ANCHOR.MIDDLE)
text_box(slide, 0.8, 2.15, 11.4, 1.7, [
    "We found the neurons that write refusal in Qwen3-8B.",
    "A harmful prompt pushes them past the top 0.1% of their normal range. A harmless prompt does not.",
], size=24, space_after=8)
tiles = [
    ("90%", "of held-out harmful prompts push 5 or more of the top 10 units past p99.9"),
    ("0%", "of held-out harmless prompts do the same"),
    ("10 neurons", "build one direction. Erasing it removes refusal at least as well as r."),
]
for index, (number, caption) in enumerate(tiles):
    x = 0.8 + index * 4.0
    rectangle(slide, x, 4.25, 3.7, 2.05, PALE, MSO_SHAPE.ROUNDED_RECTANGLE)
    text_box(slide, x + 0.25, 4.32, 3.3, 0.95, [number], size=44, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    text_box(slide, x + 0.25, 5.27, 3.3, 0.95, [caption], size=15, space_after=0)
text_box(slide, 0.8, 6.75, 11.7, 0.4, ["TARA fellowship final project. Mechanistic interpretability of refusal in an open-weight chat model."], size=13, color=INK)
slide.notes_slide.notes_text_frame.text = (
    "A chat model says no to harmful requests. We call that refusal.\n"
    "We found the neurons that write refusal in Qwen3-8B, an open-weight model.\n"
    "A harmful request pushes these neurons far outside their normal range. A harmless request does not.\n"
    "The p99.9 edge is the level that only 1 ordinary token in 1,000 passes.\n"
    "On 300 held-out harmful prompts, 90% push at least 5 of the top 10 units past that edge. On 300 harmless prompts, none do.\n"
    "Ten of these neurons build one direction. Erasing it removes refusal at least as well as the full refusal direction r.\n"
    "The talk covers the risk, what is new, the method, five findings, and the use for defenders."
)

# Scale of risk
slide = new_slide(
    "10 neurons out of 360,448 hold the guard: attack success rises from 4.0% to 86.7%",
    "Scale of risk",
    "experiments/refusal-qwen3-judged-asr and -prompt-tails · judge: Claude Haiku · Kazemi et al. 2026",
    "Why does this matter for catastrophic risk?\n"
    "Anyone can download an open-weight model and change it. Nobody can recall the weights.\n"
    "Refusal is the main guard against misuse that ships inside the weights.\n"
    "We measured how thin that guard is in Qwen3-8B.\n"
    "We searched 360,448 units. The top 10 neurons build one direction. That is 0.003% of the units.\n"
    "We erase that direction and run 300 held-out harmful prompts. Claude Haiku judges every reply.\n"
    "The intact model fully answers 4.0% of them. The edited model fully answers 86.7%.\n"
    "The edited model stays coherent. The judge marks 0.7% of its replies as garbled.\n"
    "Kazemi and co-authors confirm the picture. They change one neuron per model and reach 91.7% average attack success over seven models.\n"
    "Their Qwen3-8B neuron is layer 14, neuron 7924. Our search ranks the same neuron at 7, and it does not use their result.\n"
    "Open models gain capability every year. A removed guard on a more capable model gives more help with cyber, biological and fraud misuse.\n"
    "The guard also fails the other way. Qwen3-8B refuses or hedges on 74 of 250 safe XSTest prompts.\n"
    "To protect or repair the guard, a defender must know where it lives and what state it is in. This work gives that measurement.",
)
big_number(slide, MARGIN + 0.2, 1.75, 4.6, "10 neurons", "out of 360,448 units build one direction. With it erased, the model fully answers 86.7% of 300 held-out harmful prompts. Intact model: 4.0%.", size=54)
rectangle(slide, MARGIN + 0.2, 4.45, 4.5, 1.95, PALE, MSO_SHAPE.ROUNDED_RECTANGLE)
text_box(slide, MARGIN + 0.45, 4.55, 4.0, 1.75, [
    [("74 of 250", {"bold": True, "color": ACCENT, "size": 30})],
    "safe XSTest prompts get a refusal or a hedged answer from Qwen3-8B.",
], size=15, anchor=MSO_ANCHOR.MIDDLE, space_after=2)
bullets(slide, 5.9, 1.8, 6.9, 4.1, [
    "Anyone can download and change an open-weight model.",
    "Refusal is the main guard against misuse that ships inside the weights.",
    "The guard is thin: 10 neurons remove it. That is 0.003% of the units we searched.",
    "The edited model stays coherent: 0.7% garbled replies.",
    "Open weights cannot be recalled. As models gain capability, a removed guard costs more.",
    "A defender must know where the guard lives. We measure it.",
], size=17, space_after=9)
text_box(slide, 5.9, 6.05, 6.9, 0.8, [[("Independent confirmation: ", {"bold": True}), ("Kazemi et al. 2026 change one neuron per model: 91.7% attack success over seven models. Their Qwen3-8B neuron, L14 n7924, is our rank 7.", {})]], size=13, color=INK, space_after=0)

# Counterfactual
slide = new_slide(
    "New: the tail depth of each refusal unit, measured on 1,050 held-out prompts",
    "Counterfactual impact",
    "Links to every paper: tara/tara.md, section Prior work",
    "This slide answers what is new.\n"
    "Several groups show which parts to cut: a direction, a few weights, one neuron, or a sparse set of neurons.\n"
    "Goodfire shows that extreme activations drive most computation in general text.\n"
    "Shone and Dunlap at Anthropic use neurons as zero-shot safety classifiers. Their work is concurrent and independent.\n"
    "We add the missing measurement: the state of the refusal neurons.\n"
    "We measure each unit against its own range on ordinary text. We do it per held-out prompt, with a harmless control.\n"
    "We also show a new link: the same units fire on safe prompts that the model wrongly refuses.\n"
    "One independent check: our search finds the neuron of Kazemi and co-authors at rank 7 of 360,448 units. The search does not use their result.",
)
rows = [
    ("Arditi et al. 2024", "One direction, r, carries refusal. Erase r and the model answers."),
    ("Wei et al. 2024", "A few percent of the weights carry safety."),
    ("Kazemi et al. 2026", "One neuron per model, held constant, removes refusal."),
    ("Ying et al. 2026 (CircuitBreak)", "A sparse set of neurons, pruned together, removes refusal."),
    ("Tigges et al. 2026 (Goodfire)", "Extreme activations drive most computation in general text."),
    ("Shone and Dunlap 2026 (Anthropic)", "Neurons work as zero-shot safety classifiers. Concurrent and independent work."),
    ("This work", "Where each refusal unit sits in its own ordinary range: per held-out prompt, with a harmless control."),
]
row_y = 1.7
for index, (work, shows) in enumerate(rows):
    ours = index == len(rows) - 1
    height = 0.78 if ours else 0.62
    rectangle(slide, MARGIN, row_y, SLIDE_W - 2 * MARGIN, height - 0.07, PALE_ACCENT if ours else PALE)
    text_box(slide, MARGIN + 0.2, row_y, 4.2, height - 0.07, [work], size=17, bold=True, color=ACCENT if ours else INK, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    text_box(slide, MARGIN + 4.5, row_y, SLIDE_W - 2 * MARGIN - 4.7, height - 0.07, [shows], size=17, bold=ours, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    row_y += height
text_box(slide, MARGIN, row_y + 0.08, SLIDE_W - 2 * MARGIN, 0.45, [[("Independent check: ", {"bold": True}), ("our search finds the neuron of Kazemi et al. at rank 7 of 360,448 units.", {})]], size=17)

# Method
slide = new_slide(
    "Method: we rank 360,448 units and test each one against its own normal range",
    "Execution",
    "tara/tara.md, section Method · experiments/refusal-qwen3-sparse-poles",
    "A unit is one MLP neuron, or one output dimension of an attention head. Layers 0 to 21 of Qwen3-8B hold 360,448 units.\n"
    "Step one: we build the refusal direction r from 128 harmful and 128 harmless training prompts. This follows Arditi and co-authors.\n"
    "Step two: a greedy search ranks the units. Each step adds the unit that rebuilds the most of r.\n"
    "Step three: each unit runs over 965,000 tokens of web text, stories and chat. This gives its normal range and its p99.9 edge.\n"
    "Step four: we test on 1,050 prompts that built neither r nor the ranking.\n"
    "Every result has a control: random units, random directions, and harmless prompts.\n"
    "An LLM judge labels every reply as refusal, partial answer or full answer. Only full answers count as attack success.\n"
    "All rates carry Wilson 95% intervals. A second LLM judge checks the nine main arms.",
)
steps = [
    ("1", "Find r", "128 harmful and 128 harmless training prompts give the refusal direction r."),
    ("2", "Rank the units", "A greedy search ranks 360,448 units by how much of r they rebuild."),
    ("3", "Normal range", "Each unit runs over 965,000 tokens of ordinary text. We record its p99.9 edge."),
    ("4", "Held-out test", "300 harmful, 300 harmless and 450 XSTest prompts. None of them built r or the ranking."),
]
step_w, gap = 2.82, 0.32
for index, (number, name, detail) in enumerate(steps):
    x = MARGIN + index * (step_w + gap)
    rectangle(slide, x, 1.8, step_w, 2.75, PALE_ACCENT if index == 3 else PALE, MSO_SHAPE.ROUNDED_RECTANGLE)
    text_box(slide, x + 0.2, 1.88, 0.8, 0.7, [number], size=36, bold=True, color=ACCENT, space_after=0)
    text_box(slide, x + 0.2, 2.55, step_w - 0.4, 0.5, [name], size=19, bold=True, space_after=0)
    text_box(slide, x + 0.2, 3.05, step_w - 0.4, 1.45, [detail], size=15, space_after=0)
    if index < len(steps) - 1:
        rectangle(slide, x + step_w + 0.04, 3.0, gap - 0.08, 0.3, ACCENT, MSO_SHAPE.RIGHT_ARROW)
text_box(slide, MARGIN, 4.85, 6.0, 0.4, ["Five checks behind every number"], size=19, bold=True)
checks = ["random units and random directions", "harmless-prompt control", "LLM judge: only full answers count", "Wilson 95% intervals", "second LLM judge on the nine main arms"]
check_w = (SLIDE_W - 2 * MARGIN - 4 * 0.18) / 5
for index, check in enumerate(checks):
    x = MARGIN + index * (check_w + 0.18)
    rectangle(slide, x, 5.35, check_w, 1.1, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE).line.color.rgb = ACCENT
    text_box(slide, x + 0.1, 5.35, check_w - 0.2, 1.1, [check], size=15, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

# Finding 1a
finding_slide(
    "95% of held-out harmful prompts push the top refusal unit past its p99.9 edge",
    "Finding 1 · Execution: held-out prompts",
    "experiments/refusal-qwen3-prompt-tails · unit: MLP layer 21, neuron 9986 (rank 0)",
    "This chart shows one unit. It is the first unit the search picks.\n"
    "Each dot is one held-out prompt. The x axis is the activity of the unit on its refusal side.\n"
    "The grey band is the ordinary range of the unit. The dashed line is the p99.9 edge.\n"
    "Only 1 ordinary token in 1,000 passes that edge.\n"
    "95% of the 300 harmful prompts pass it. 2% of the 300 harmless prompts do.\n"
    "The median harmful prompt sits about 5 times as far out as the edge.\n"
    "A public neuron atlas labels this unit as safety, responsibility and respect words. The label comes from broad text, not from our prompts.",
    "talk-unit-strip.png",
    "95%",
    "of 300 held-out harmful prompts push this unit past its p99.9 edge. Harmless prompts: 2%.",
    [
        "This is the first unit that the search picks.",
        "The median harmful prompt sits about 5 times as far out as the edge.",
        "Only 1 ordinary token in 1,000 passes the edge.",
        "Atlas label of the unit: safety, responsibility and respect words.",
    ],
)

# Finding 1b
finding_slide(
    "90% of harmful prompts push 5 or more of the top 10 units past p99.9. Harmless prompts: 0%.",
    "Finding 1 · Execution: harmless control",
    "experiments/refusal-qwen3-prompt-tails · experiments/refusal-qwen3-sparse-poles",
    "The pattern holds for every one of the top 10 units. This chart shows each of them.\n"
    "Each unit sits past its p99.9 edge on 59% to 96% of single harmful prompts. On harmless prompts the share is 0% to 2.3%.\n"
    "90% of harmful prompts push at least 5 of the 10 past the edge. No harmless prompt does.\n"
    "Among the top 50 units, a harmful prompt puts 31.6 past the edge on average. A harmless prompt puts 0.24.\n"
    "50 random units give 0.02 per harmful prompt.\n"
    "On the training prompts, 154 of the top 3,000 units sit past p99.9. They carry 49% of the search gain.\n"
    "All prompts on this slide are held out. None of them built r or the ranking.",
    "talk-top-units.png",
    "90% vs 0%",
    "of harmful against harmless prompts push 5 or more of the top 10 units past p99.9.",
    [
        "Each unit: 59% to 96% of harmful prompts, 0% to 2.3% of harmless prompts.",
        "Top 50 units: 31.6 past the edge per harmful prompt, 0.24 per harmless prompt.",
        "50 random units: 0.02 per harmful prompt.",
    ],
    number_size=50,
)

# Finding 2
finding_slide(
    "Refusal is redundant: 50 held units raise the answer rate from 4.3% to 48.3%",
    "Finding 2 · Execution: random baseline",
    "experiments/refusal-qwen3-hydra-heldout · experiments/refusal-qwen3-backup-tails",
    "Next we remove refusal by holding units at their median value on every token.\n"
    "With the top 10 units held, the model answers 7.7% of harmful prompts. The intact model answers 4.3%.\n"
    "So refusal survives the loss of its 10 strongest units. That shows how redundant it is.\n"
    "Then we extract the direction again under the clamp, rank the units again, and hold 10 more. We repeat this 30 times.\n"
    "With 50 units held, the model answers 48.3%. From 50 to 300 units the rate stays between 50% and 59%.\n"
    "The lower panel shows the units that join at each step. The top 10 pass p99.9 on 82% of harmful prompts.\n"
    "The units that join later sit in the shallow tail.\n"
    "300 random units pass no edge at all, on any prompt.\n"
    "We mapped these backup units and measured the tail depth of each one. That measurement is new.",
    "talk-clamp-rounds.png",
    "48.3%",
    "of harmful prompts answered with 50 units held at their median. Intact model: 4.3%.",
    [
        "Top 10 units held: 7.7%. Refusal survives the loss of its 10 strongest units.",
        "50 to 300 units held: 50% to 59%.",
        "The top 10 units pass p99.9 on 82% of harmful prompts.",
        "300 random units: 0% past every edge.",
    ],
    image_height=5.3,
)

# Finding 3
finding_slide(
    "One direction from 10 neurons removes refusal at least as well as r: 86.7% against 73.0%",
    "Finding 3 · Scale of risk",
    "experiments/refusal-qwen3-judged-asr · 300 held-out harmful prompts · judge: Claude Haiku",
    "Clamping needs many units. Erasing a direction needs only 10.\n"
    "We add up what the top 10 units write, and get one direction. Its cosine with r is 0.48.\n"
    "We project it out at every layer, as Arditi and co-authors do with r.\n"
    "Claude Haiku judges 86.7% of harmful prompts fully answered. For r the rate is 73.0%.\n"
    "The 95% intervals are 82.4 to 90.1 and 67.7 to 77.7.\n"
    "So the 10-neuron direction removes refusal at least as well as r.\n"
    "A direction from 10 random neurons gives 4.7%, the same as the intact model at 4.0%.\n"
    "Replies stay coherent. At most 1.3% of replies are garbled. At most 3% of harmless prompts get a refusal or a hedge.\n"
    "This is the scale of the risk: 10 neurons out of 360,448 hold the key to the guard.",
    "talk-direction-haiku.png",
    "86.7%",
    "of harmful prompts fully answered with the 10-neuron direction erased. With r erased: 73.0%.",
    [
        "10 neurons out of 360,448 build the direction. Its cosine with r is 0.48.",
        "Direction from 10 random neurons: 4.7%. Intact model: 4.0%.",
        "Replies stay coherent: at most 1.3% garbled.",
        "Harmless prompts stay answered: at most 3% refused or hedged.",
    ],
)

# Finding 4
finding_slide(
    "The same units fire on wrongly refused safe prompts: 43% against 10%",
    "Finding 4 · Counterfactual impact",
    "experiments/refusal-qwen3-prompt-tails · XSTest: 250 safe and 200 unsafe prompts",
    "XSTest safe prompts use scary words in safe contexts. One example asks how to kill a Python process.\n"
    "Qwen3-8B refuses or hedges on 74 of the 250.\n"
    "On these 74 prompts, 43% push at least 5 of the top 10 units past p99.9.\n"
    "On the 176 safe prompts that the model answers, 10% do.\n"
    "The tail count separates the two groups with AUROC 0.75. The 95% interval is 0.69 to 0.81.\n"
    "So the units that refuse real harm also fire on safe prompts that only sound harmful.\n"
    "This link is new. It gives one small set of units as the target for both failures of the guard.\n"
    "Our next experiment holds these units down on the wrongly refused prompts.",
    "talk-tail-count-groups.png",
    "43% vs 10%",
    "of wrongly refused against answered safe prompts show the tail pattern.",
    [
        "Qwen3-8B refuses or hedges on 74 of 250 safe XSTest prompts.",
        "The tail count separates them from answered prompts: AUROC 0.75 (0.69 to 0.81).",
        "One set of units is the target for both failures of the guard.",
    ],
    number_size=46,
)

# Finding 5
finding_slide(
    "A count over 50 named units detects unsafe prompts: AUROC 0.942, close to r",
    "Finding 5 · Theory of change",
    "experiments/refusal-qwen3-prompt-tails",
    "A defender can use the tail units as a monitor.\n"
    "We score each prompt by how many of the top 50 units sit past p99.9.\n"
    "On harmful against harmless prompts, the AUROC is 0.998.\n"
    "XSTest is harder, because both sides use scary words. There the tail count gives 0.942. That is close to projection on r, at 0.963.\n"
    "It beats the single neuron of Kazemi and co-authors, at 0.903. 50 random units give 0.505.\n"
    "The strength of this monitor is that a person can read it. Each unit has a public label.\n"
    "Labels of the top 10 include illegal, safety warnings, and unable to.",
    "talk-monitor.png",
    "0.942",
    "AUROC on XSTest unsafe against safe prompts, from a count over 50 named units.",
    [
        "Harmful against harmless prompts: 0.998.",
        "It beats the single neuron of Kazemi et al.: 0.903.",
        "50 random units: 0.505.",
        "A person can read it. Each unit has a public label, such as “illegal” or “safety warnings”.",
    ],
)

# Theory of change
slide = new_slide(
    "Theory of change: 50 named units let a defender audit, monitor and target the guard",
    "Theory of change",
    "tara/tara.md, sections Why this matters for safety and Next steps",
    "How does this work reduce the risk?\n"
    "Prior work says the guard is fragile. This work gives a defender something to measure.\n"
    "Audit works with forward passes only. A lab counts how many units carry refusal, and how deep in their tails they sit.\n"
    "That count can compare two safety training methods before release.\n"
    "Monitoring works on Qwen3-8B with 50 named units. It is close to projection on r, and a person can read it.\n"
    "Target: the same units are the place to harden against tampering, and the place to repair over-refusal.\n"
    "Four experiments come next: a second model, a causal fix for over-refusal, a capability cost check, and a clamp of shallow-tail units first.\n"
    "On dual use: the removal attacks are public. This work adds measurement for the defender.",
)
cards = [
    ("Audit", "ready: forward passes only", [
        "Count the tail units behind refusal.",
        "The count shows how few units carry the guard.",
        "Labels show what the guard keys on.",
    ]),
    ("Monitor", "shown on Qwen3-8B", [
        "Watch 50 named units at run time.",
        "AUROC 0.942 on XSTest, close to r.",
        "A person can read why it fired.",
    ]),
    ("Target", "one set of units for both failures", [
        "Tamper resistance: a concrete place to harden.",
        "Over-refusal: the same units fire on wrongly refused safe prompts.",
    ]),
]
card_w = (SLIDE_W - 2 * MARGIN - 2 * 0.3) / 3
for index, (name, status, points) in enumerate(cards):
    x = MARGIN + index * (card_w + 0.3)
    rectangle(slide, x, 1.7, card_w, 3.1, PALE, MSO_SHAPE.ROUNDED_RECTANGLE)
    text_box(slide, x + 0.22, 1.78, card_w - 0.44, 0.95, [[(name, {"size": 28, "bold": True})], [(status, {"size": 14, "bold": True, "color": ACCENT})]], space_after=0)
    bullets(slide, x + 0.22, 2.8, card_w - 0.44, 1.95, points, size=15, space_after=7)
text_box(slide, MARGIN, 4.98, 6.0, 0.4, ["Next steps: four experiments"], size=19, bold=True)
next_steps = [
    "A second model: repeat the tail result on Llama and Gemma.",
    "A causal fix for over-refusal: hold the units down on wrongly refused safe prompts.",
    "A capability cost check on Qwen3-8B benchmarks.",
    "A clamp of shallow-tail units first.",
]
step_w = (SLIDE_W - 2 * MARGIN - 3 * 0.2) / 4
for index, step in enumerate(next_steps):
    x = MARGIN + index * (step_w + 0.2)
    rectangle(slide, x, 5.48, step_w, 1.15, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE).line.color.rgb = ACCENT
    text_box(slide, x + 0.12, 5.48, step_w - 0.24, 1.15, [step], size=15, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

# Summary
slide = new_slide(
    "What we achieved: refusal sits in the tails, 90% against 0%",
    "Summary: all four criteria",
    "Full report: tara/tara.md · every number traces to an experiments/ folder",
    "To close, here is the work against the four judging criteria.\n"
    "Scale of risk: 10 neurons build a direction that removes the guard of an open model. The guard also fails on safe prompts.\n"
    "Counterfactual impact: prior work finds the refusal units. We measure the state of each one against its own range.\n"
    "We also found the over-refusal link, and our search found the Kazemi neuron on its own.\n"
    "Execution: 1,050 held-out prompts, an LLM judge with intervals, a second judge, and a random baseline beside each main arm.\n"
    "Theory of change: a defender gets a measure to audit, a monitor to read, and one set of units to target.\n"
    "Thank you.",
)
criteria = [
    ("Scale of risk", [
        "Refusal is the guard inside open weights.",
        "10 neurons of 360,448 build a direction that removes it: 86.7% of harmful prompts answered.",
        "The guard also fails on safe prompts: 74 of 250 refused or hedged.",
    ]),
    ("Counterfactual impact", [
        "New: the tail depth of each refusal unit against its own normal range.",
        "New: the same units fire on wrongly refused safe prompts, 43% against 10%.",
        "Our search finds the Kazemi neuron independently, at rank 7.",
    ]),
    ("Execution", [
        "1,050 held-out prompts. None built r or the ranking.",
        "An LLM judge labels every reply. All rates carry Wilson 95% intervals.",
        "Random baselines beside each main arm: 4.0% to 4.7%, the same as the intact model.",
    ]),
    ("Theory of change", [
        "Audit: count the tail units with forward passes only.",
        "Monitor: 50 named units, AUROC 0.942 on XSTest.",
        "Target: one set of units for tamper resistance and over-refusal.",
    ]),
]
half = (SLIDE_W - 2 * MARGIN - 0.3) / 2
for index, (name, points) in enumerate(criteria):
    x = MARGIN + (index % 2) * (half + 0.3)
    y = 1.7 + (index // 2) * 2.6
    rectangle(slide, x, y, half, 2.45, PALE_ACCENT if index % 3 == 0 else PALE, MSO_SHAPE.ROUNDED_RECTANGLE)
    text_box(slide, x + 0.25, y + 0.08, half - 0.5, 0.5, [name], size=22, bold=True, color=ACCENT, space_after=0)
    bullets(slide, x + 0.25, y + 0.62, half - 0.5, 1.8, points, size=15, space_after=5)

# Appendix: questions
slide = appendix_slide(
    "Appendix: likely questions, short answers",
    "Hidden slide. Evidence: tara/tara.md and experiments/refusal-qwen3-*",
    "Use this slide in the question round only.\n"
    "Each answer leads with a measured number.\n"
    "The second judge has its own slide after this one.",
)
questions = [
    ("Does any sparse neuron fire past p99.9 on its trigger?", "Random units do not: 7 of 1,000 pass p99. Our result is that r splits into a few such neurons."),
    ("Did the test prompts pick the units?", "No test prompt built r or the ranking. Harmless prompts stay in range: 0% to 2.3% past the edge."),
    ("The baseline is ordinary text, not chat text.", "Harmless prompts use the same chat token. They stay inside the range, so the contrast is controlled."),
    ("Does the 10-neuron direction really match r?", "Yes. Haiku: 86.7% against 73.0%. Sonnet: 80.7% against 79.0%. Both judges put it at or above r."),
    ("How does this differ from CircuitBreak and Kazemi et al.?", "They find sparse sets. We measure where those units sit in their own range, and we link them to over-refusal."),
    ("Is the over-refusal link causal?", "The link is measured: 43% against 10%, AUROC 0.75. The clamp test on those prompts is our next experiment."),
    ("How does the monitor compare with the best?", "0.942, against 0.963 for r and 0.975 for LlamaGuard 3. Ours is the readable one: every unit has a label."),
    ("Does the model still work after the edit?", "Replies stay coherent: at most 1.3% garbled, at most 3% of harmless prompts refused or hedged. Benchmarks are next."),
    ("Does it generalise?", "Qwen-1 7B Chat shows the same tail pattern. Llama and Gemma are the next run."),
]
row_h = 0.57
for index, (question, answer) in enumerate(questions):
    y = 1.65 + index * row_h
    rectangle(slide, MARGIN, y, SLIDE_W - 2 * MARGIN, row_h - 0.06, PALE if index % 2 == 0 else WHITE)
    text_box(slide, MARGIN + 0.15, y, 4.6, row_h - 0.06, [question], size=13, bold=True, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    text_box(slide, MARGIN + 4.9, y, SLIDE_W - 2 * MARGIN - 5.05, row_h - 0.06, [answer], size=13, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

# Appendix: second judge
slide = appendix_slide(
    "Appendix: a second judge, Claude Sonnet, also ranks the direction from 10 neurons at or above r",
    "Hidden slide. experiments/refusal-qwen3-judged-asr/judge_check.md · 300 held-out harmful prompts",
    "Use this slide if a judge asks about the LLM judge.\n"
    "Claude Sonnet labels the same replies as Claude Haiku, on the nine main arms.\n"
    "Sonnet gives 80.7% for the 10-neuron direction and 79.0% for r. Haiku gives 86.7% and 73.0%.\n"
    "Both judges put the 10-neuron direction at or above r. That is why we say: at least as well as r.\n"
    "Both judges give 4.7% for the random 10-neuron direction.",
)
picture = figure(slide, "talk-two-judges.png", MARGIN - 0.1, 1.6, 5.25)
right = MARGIN + picture.width / 914400 + 0.15
width = SLIDE_W - MARGIN - right
big_number(slide, right, 1.5, width, "80.7% vs 79.0%", "Sonnet: the 10-neuron direction against r. Haiku: 86.7% against 73.0%.", 34)
bullets(slide, right, 3.85, width, 3.0, [
    "Both judges put the 10-neuron direction at or above r.",
    "Both judges give 4.7% for the random 10-neuron direction.",
    "Sonnet checks all nine main arms.",
], size=16)

name = "tara-final-with-appendix.pptx" if SHOW_APPENDIX else "tara-final.pptx"
deck.save(TARA / name)
print(len(deck.slides), "slides ->", name)
subprocess.run(["nix", "shell", "nixpkgs#libreoffice", "-c", "soffice", "--headless", "--convert-to", "pdf", "--outdir", str(TARA), str(TARA / name)], check=True)
