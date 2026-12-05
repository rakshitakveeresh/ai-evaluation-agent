from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageChops
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'outputs' / 'evaluation_results.json'
OUTPUT = ROOT / 'outputs' / 'CEO_presentation.pptx'
LOGO_IMAGE = ROOT / 'deliverables' / 'roland_berger_logo.png'

NAVY = RGBColor(24, 50, 75)
BLUE = RGBColor(82, 119, 155)
TEAL = RGBColor(22, 135, 125)
ORANGE = RGBColor(204, 112, 67)
LIGHT = RGBColor(233, 238, 242)
PALE = RGBColor(246, 248, 249)
WHITE = RGBColor(255, 255, 255)
INK = RGBColor(36, 49, 59)
MUTED = RGBColor(96, 111, 121)
RULE = RGBColor(210, 219, 224)


def logo_stream():
    with PILImage.open(LOGO_IMAGE) as image:
        image = image.convert('RGB')
        background = PILImage.new('RGB', image.size, 'white')
        bounds = ImageChops.difference(image, background).getbbox()
        if bounds is None:
            raise ValueError(f'Logo image is blank: {LOGO_IMAGE}')
        left, top, right, bottom = bounds
        padding = 8
        bounds = (
            max(0, left - padding),
            max(0, top - padding),
            min(image.width, right + padding),
            min(image.height, bottom + padding),
        )
        buffer = BytesIO()
        image.crop(bounds).save(buffer, format='PNG')
        buffer.seek(0)
        return buffer


def add_box(slide, x, y, w, h, fill, line=None, radius=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    if radius:
        shape.adjustments[0] = 0.08
    return shape


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text,
    size=12,
    color=INK,
    bold=False,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    margin=0,
    font='Arial',
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = align
    paragraph.font.name = font
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    return box


def add_header(slide, title, subtitle, page):
    add_text(slide, 0.62, 0.28, 12.05, 0.54, title, size=23, color=NAVY, bold=True)
    add_text(slide, 0.65, 0.88, 11.9, 0.33, subtitle, size=10.5, color=MUTED)
    add_box(slide, 0.65, 1.28, 12.0, 0.018, RULE)
    add_text(
        slide,
        0.65,
        7.19,
        10.6,
        0.16,
        f'CONFIDENTIAL  |  HUMAN SIMULATION EVALUATION  |  {page}',
        size=7.5,
        color=MUTED,
    )
    slide.shapes.add_picture(
        logo_stream(),
        Inches(11.85),
        Inches(7.02),
        width=Inches(0.9),
        height=Inches(0.45),
    )


def add_card(slide, x, y, w, h, accent, weight, heading, body, rationale):
    add_box(slide, x, y, w, h, WHITE, RULE, radius=True)
    add_box(slide, x, y, 0.08, h, accent, accent)
    add_text(slide, x + 0.25, y + 0.19, w - 0.48, 0.56, weight, size=26, color=accent, bold=True)
    add_text(slide, x + 0.25, y + 0.82, w - 0.48, 0.35, heading, size=15, color=NAVY, bold=True)
    add_text(slide, x + 0.25, y + 1.25, w - 0.48, 0.62, body, size=11, color=INK)
    add_text(slide, x + 0.25, y + 1.96, w - 0.48, 0.42, rationale, size=9.2, color=MUTED)


def add_metric_bar(slide, x, y, label, value, color, width=5.1):
    add_text(slide, x, y, 2.45, 0.22, label, size=10, color=INK, bold=True)
    add_text(slide, x + width - 0.48, y - 0.02, 0.48, 0.25, f'{value:.1f}', size=10, color=NAVY, bold=True, align=PP_ALIGN.RIGHT)
    add_box(slide, x, y + 0.3, width, 0.16, LIGHT, LIGHT, radius=True)
    add_box(slide, x, y + 0.3, max(0.08, width * value / 100), 0.16, color, color, radius=True)


def excerpt(text: str, limit: int) -> str:
    text = ' '.join(text.split())
    text = text.replace(' ml ', ' millilitres ')
    text = text.replace('AI ', 'the simulation ').replace('AI.', 'the simulation.')
    if len(text) <= limit:
        return text
    return f'{text[:limit - 1].rsplit(" ", 1)[0]}…'


def build():
    if not DATA.is_file():
        raise FileNotFoundError(f'Evaluation results not found: {DATA}')
    if not LOGO_IMAGE.is_file():
        raise FileNotFoundError(f'Roland Berger logo not found: {LOGO_IMAGE}')
    data = json.loads(DATA.read_text(encoding='utf-8'))
    summary = data['summary']
    pairs = data['pairs']
    sample_pair = next((pair for pair in pairs if pair.get('id') == 8), None)
    if sample_pair is None:
        raise ValueError('Expected representative example pair 8 in evaluation results')

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: the method and why its dimensions matter.
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = PALE
    add_header(
        slide,
        'The Human Fidelity Index measures how closely simulations reflect real people',
        'It combines meaning, individual preferences and factual consistency; text similarity alone cannot measure all three.',
        1,
    )

    weights = data['metadata']['weights']
    cards = [
        (
            BLUE,
            f"{weights['semantic_fidelity_weight']:.0%}",
            'Meaning preserved',
            'Does the simulated answer keep the meaning of the person’s response?',
            'Several language checks are combined; simple word overlap does not determine the score.',
        ),
        (
            TEAL,
            f"{weights['behavioural_fidelity_weight']:.0%}",
            'Individual behaviour',
            'Does it retain the person’s preferences, behaviour, personality and context?',
            'Largest weight because representing the individual is the core objective.',
        ),
        (
            ORANGE,
            f"{weights['factual_consistency_weight']:.0%}",
            'Factual consistency',
            'Does it avoid contradicting or adding details about the person?',
            'Contradictions count twice as much as details unsupported by the person’s answers.',
        ),
    ]
    for i, card in enumerate(cards):
        add_card(slide, 0.68 + i * 4.08, 1.58, 3.82, 2.55, *card)

    add_text(slide, 0.72, 4.48, 3.2, 0.3, 'HOW A SCORE BECOMES AN ACTION', size=10, color=NAVY, bold=True)
    steps = [
        ('01', 'Compare', 'Participant and simulated answers'),
        ('02', 'Assess', 'Meaning, behaviour, claims'),
        ('03', 'Combine', 'Weighted score out of 100'),
        ('04', 'Focus', 'Find gaps by person/category'),
    ]
    step_x = [0.72, 3.82, 6.92, 10.02]
    for i, (number, heading, detail) in enumerate(steps):
        x = step_x[i]
        add_box(slide, x, 4.93, 2.62, 1.1, WHITE, RULE, radius=True)
        add_text(slide, x + 0.16, 5.08, 0.42, 0.25, number, size=10, color=TEAL, bold=True)
        add_text(slide, x + 0.65, 5.03, 1.8, 0.27, heading, size=12, color=NAVY, bold=True)
        add_text(slide, x + 0.65, 5.38, 1.82, 0.42, detail, size=9, color=MUTED)
        if i < 3:
            add_text(slide, x + 2.72, 5.23, 0.32, 0.3, '›', size=20, color=TEAL, bold=True, align=PP_ALIGN.CENTER)

    add_box(slide, 0.72, 6.31, 11.9, 0.54, LIGHT, LIGHT, radius=True)
    add_text(
        slide,
        0.9,
        6.43,
        11.55,
        0.25,
        f"Evidence base: {summary['n_pairs']} human–simulation response pairs • 3 participants • 4 consumer-research categories  |  Weights: 30% meaning, 50% individual behaviour, 20% factual consistency",
        size=9.5,
        color=NAVY,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    # Slide 2: evidence and an observed response-level example.
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = PALE
    add_header(
        slide,
        'Simulations retain some facts, but miss important differences between individuals',
        'All scores are out of 100; higher means closer alignment with the participant. These results identify improvement areas, not replacement readiness.',
        2,
    )

    metrics = [
        (f"{summary['overall_human_fidelity_index']:.1f}", 'OVERALL SCORE / 100', NAVY),
        (f"{summary['dimension_scores']['factual_consistency']:.1f}", 'STRONGEST: FACTUAL CONSISTENCY', TEAL),
        (f"{summary['dimension_scores']['personality_fidelity']:.1f}", 'LOWEST: PERSONALITY MATCH', ORANGE),
    ]
    for i, (value, label, accent) in enumerate(metrics):
        x = 0.7 + i * 2.35
        add_box(slide, x, 1.52, 2.13, 0.95, WHITE, RULE, radius=True)
        add_text(slide, x + 0.14, 1.62, 1.85, 0.44, value, size=24, color=accent, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, x + 0.12, 2.13, 1.88, 0.2, label, size=7.7, color=MUTED, bold=True, align=PP_ALIGN.CENTER)

    add_box(slide, 7.95, 1.52, 4.65, 0.95, NAVY, NAVY, radius=True)
    add_text(slide, 8.18, 1.68, 4.18, 0.28, '30 RESPONSE PAIRS  |  3 PARTICIPANTS  |  4 CATEGORIES', size=10, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, 8.18, 2.05, 4.18, 0.23, 'Category results vary; two categories have only 3 answers each.', size=9, color=RGBColor(220, 230, 235), align=PP_ALIGN.CENTER)

    add_box(slide, 0.7, 2.75, 4.05, 2.3, WHITE, RULE, radius=True)
    add_text(slide, 0.95, 2.94, 3.5, 0.3, 'SCORES BY EVALUATION AREA / 100', size=10, color=NAVY, bold=True)
    dimension_scores = summary['dimension_scores']
    add_metric_bar(slide, 0.97, 3.39, 'Meaning preserved', dimension_scores['semantic_fidelity'], BLUE, width=3.45)
    add_metric_bar(slide, 0.97, 3.91, 'Individual behaviour', dimension_scores['behavioural_fidelity'], ORANGE, width=3.45)
    add_metric_bar(slide, 0.97, 4.43, 'Factual consistency', dimension_scores['factual_consistency'], TEAL, width=3.45)

    add_box(slide, 4.95, 2.75, 7.65, 3.18, WHITE, RULE, radius=True)
    add_text(slide, 5.2, 2.94, 7.1, 0.28, 'A REAL EXAMPLE  |  PREFERRED BODY-WASH PACKAGING', size=10, color=NAVY, bold=True)
    human = f'“{excerpt(sample_pair["human_answer"], 90)}”'
    ai = f'“{excerpt(sample_pair["ai_answer"], 105)}”'
    add_text(slide, 5.22, 3.38, 1.02, 0.22, 'PARTICIPANT', size=8, color=TEAL, bold=True)
    add_text(slide, 6.18, 3.32, 6.12, 0.5, human, size=11, color=INK)
    add_box(slide, 5.2, 3.94, 7.1, 0.012, RULE)
    add_text(slide, 5.22, 4.13, 1.02, 0.22, 'SIMULATED', size=8, color=ORANGE, bold=True)
    add_text(slide, 6.18, 4.05, 6.12, 0.55, ai, size=11, color=INK)
    add_box(slide, 5.2, 4.73, 7.1, 0.88, LIGHT, LIGHT, radius=True)
    add_text(
        slide,
        5.4,
        4.88,
        6.7,
        0.56,
        excerpt(sample_pair['llm_judge']['explanation'], 205),
        size=9.5,
        color=NAVY,
    )

    add_text(
        slide,
        0.82,
        6.19,
        11.7,
        0.47,
        f"Across 30 pairs, the automated evaluator flagged {summary['contradiction_count']} contradictions, {summary['unsupported_claim_count']} details not supported by the answers and {summary['lost_nuance_count']} lost nuances. "
        '“Unsupported” means not evidenced in the answer, not necessarily false. Human review is needed; this small sample is exploratory.',
        size=9.2,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    # Slide 3: leadership recommendation and explicit decision.
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = PALE
    add_header(
        slide,
        'Use the score to guide improvement—not to replace consumer research',
        'Adopt the measure as an early quality check, then prove it is reliable before business decisions depend on it.',
        3,
    )

    recommendations = [
        (
            '01',
            'RETAIN',
            'Keep the three checks',
            'Retain the meaning, individual-behaviour and factual checks. A fluent response should not pass if it misrepresents a person.',
            BLUE,
        ),
        (
            '02',
            'REFINE',
            'Improve the weakest area',
            'Focus on personality and preference consistency. Compare automated ratings with trained human reviewers and interview evidence.',
            TEAL,
        ),
        (
            '03',
            'VALIDATE',
            'Prove reliability',
            'Test more people, categories and situations. Have human reviewers independently assess a sample before setting any use threshold.',
            ORANGE,
        ),
    ]
    for i, (number, label, heading, body, accent) in enumerate(recommendations):
        x = 0.7 + i * 4.12
        add_box(slide, x, 1.65, 3.83, 2.82, WHITE, RULE, radius=True)
        add_box(slide, x, 1.65, 3.83, 0.1, accent, accent)
        add_text(slide, x + 0.23, 1.94, 0.72, 0.4, number, size=19, color=accent, bold=True)
        add_text(slide, x + 1.05, 2.0, 2.5, 0.25, label, size=9, color=accent, bold=True)
        add_text(slide, x + 0.24, 2.56, 3.35, 0.45, heading, size=17, color=NAVY, bold=True)
        add_text(slide, x + 0.24, 3.16, 3.35, 1.04, body, size=11, color=INK)

    add_box(slide, 0.7, 4.9, 11.95, 1.42, NAVY, NAVY, radius=True)
    add_text(slide, 1.0, 5.12, 2.5, 0.26, 'DECISION REQUESTED', size=10, color=RGBColor(171, 205, 215), bold=True)
    add_text(
        slide,
        1.0,
        5.48,
        11.2,
        0.62,
        'Approve a validation phase: compare simulation scores with human reviewers across a larger, representative sample before using simulations to guide important consumer decisions.',
        size=15,
        color=WHITE,
        bold=True,
    )
    add_text(
        slide,
        0.85,
        6.57,
        11.65,
        0.3,
        'Success means scores reliably agree with human reviewers—not simply that the score increases.',
        size=9.5,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    return OUTPUT


if __name__ == '__main__':
    print(build())
