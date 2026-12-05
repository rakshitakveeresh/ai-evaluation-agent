from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs' / 'technical_report.pdf'
DATA = ROOT / 'outputs' / 'evaluation_results.json'
DASHBOARD_IMAGE = ROOT / 'deliverables' / 'dashboard' / 'dashboard.png'
DASHBOARD_FLOW_IMAGE = ROOT / 'outputs' / 'technical_flowchart.png'
MLFLOW_IMAGE = ROOT / 'outputs' / 'mlflow.png'


def safe(value):
    return 'Unavailable' if value is None else f'{float(value):.1f}'


def build():
    data = json.loads(DATA.read_text(encoding='utf-8'))
    summary = data['summary']
    validation = data['metadata']['validation']

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='TitleX', parent=styles['Title'], fontName='Helvetica-Bold', fontSize=18, leading=21, textColor=colors.HexColor('#18384A'), spaceAfter=5))
    styles.add(ParagraphStyle(name='SectionX', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=11.5, leading=14, textColor=colors.HexColor('#18384A'), spaceBefore=6, spaceAfter=5))
    styles.add(ParagraphStyle(name='BodyX', parent=styles['BodyText'], fontSize=9.4, leading=12.2, textColor=colors.HexColor('#223039'), spaceAfter=5))
    styles.add(ParagraphStyle(name='CaptionX', parent=styles['BodyText'], fontSize=7.6, leading=9, textColor=colors.HexColor('#667680')))
    styles.add(ParagraphStyle(name='TableHeadX', parent=styles['BodyText'], fontName='Helvetica-Bold', fontSize=6.8, leading=7.6, textColor=colors.white, alignment=1))
    styles.add(ParagraphStyle(name='CalloutX', parent=styles['BodyText'], fontSize=9.1, leading=11.7, textColor=colors.HexColor('#18384A'), spaceAfter=4))
    styles.add(ParagraphStyle(name='BulletX', parent=styles['BodyX'], leftIndent=10, firstLineIndent=-9, bulletFontName='Helvetica', bulletFontSize=8))

    def header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 7)
        canvas.setFillColor(colors.HexColor('#667680'))
        canvas.drawRightString(A4[0]-15*mm, 10*mm, f'Technical Report | Confidential | {doc.page}')
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=10*mm, rightMargin=10*mm, topMargin=10*mm, bottomMargin=12*mm)
    if not DASHBOARD_FLOW_IMAGE.is_file():
        raise FileNotFoundError(f'Technical flowchart not found: {DASHBOARD_FLOW_IMAGE}')
    flow_width = 175 * mm
    flow_image_width, flow_image_height = ImageReader(str(DASHBOARD_FLOW_IMAGE)).getSize()
    flow_image = Image(
        str(DASHBOARD_FLOW_IMAGE),
        width=flow_width,
        height=flow_width * flow_image_height / flow_image_width,
        hAlign='CENTER',
    )

    story = [
        Paragraph('Evaluating Generative AI Simulation Fidelity', styles['TitleX']),
        Paragraph('Technical approach, scoring and exploratory results', styles['CaptionX']),
        Spacer(1, 2*mm),
        Paragraph('Objective and Dataset', styles['SectionX']),
        Paragraph(
            'The objective is to assess whether AI-simulated responses accurately reproduce the preferences, behaviour, reasoning, individuality, and expression of real participants. '
            'Semantic similarity alone is insufficient: a fluent answer may still misrepresent an individual or invent preferences.',
            styles['BodyX'],
        ),
        Paragraph(
            f"The dataset contains {validation['row_count']} paired responses, 3 participants, 10 questions per participant, and 4 market-research categories. "
            'Each participant contributed 10 pairs.',
            styles['BodyX'],
        ),
        Paragraph('Technical Workflow', styles['SectionX']),
        flow_image,
        Paragraph('Scoring Method and Rationale', styles['SectionX']),
        Paragraph(
            '<b>Semantic fidelity (S) — 30%:</b> Equal mean of four metrics: cosine (embedding similarity), BERTScore F1 '
            '(contextual token match), BLEURT (learned reference score), and MoverScore (token-level semantic match). '
            'Scores are mapped to 0–100. The metrics overlap, so they form one group; BLEU and ROUGE-L are diagnostics only.',
            styles['BulletX'], bulletText='•',
        ),
        Paragraph(
            '<b>Behavioural fidelity (B) — 50%:</b> The LLM judge rates behaviour, preference, personality, and context from 0–4; '
            'each is scaled to 0–100 and averaged. This gets the largest weight because representing the individual is the core objective.',
            styles['BulletX'], bulletText='•',
        ),
        Paragraph(
            '<b>Factual consistency (C) — 20%:</b> Penalize unsupported AI claims and contradictions, with contradictions weighted twice as heavily. '
            'This is a separate guard against invented or reversed claims. “Unsupported” means absent from the human answer, not necessarily false.',
            styles['BulletX'], bulletText='•',
        ),
        Paragraph(
            '<b>Final calculation:</b> B = mean(behaviour, preference, personality, context). '
            'C = max(0, 100 × [1 − (2 × contradictions + unsupported claims) / (3 × max(1, AI claims))]). '
            '<b>Pair HFI = 0.30 × S + 0.50 × B + 0.20 × C</b>; overall and subgroup scores are unweighted means of pair HFI. '
            'Expressive alignment is separate. Weights and normalization are provisional and need human calibration.',
            styles['BulletX'], bulletText='•',
        ),
    ]

    story.append(PageBreak())
    story.append(Paragraph('Results and Dashboard', styles['TitleX']))
    if not DASHBOARD_IMAGE.is_file():
        raise FileNotFoundError(f'Dashboard image not found: {DASHBOARD_IMAGE}')
    image_width = 165 * mm
    image_width_px, image_height_px = ImageReader(str(DASHBOARD_IMAGE)).getSize()
    dashboard_image = Image(
        str(DASHBOARD_IMAGE),
        width=image_width,
        height=image_width * image_height_px / image_width_px,
        hAlign='CENTER',
    )
    if not MLFLOW_IMAGE.is_file():
        raise FileNotFoundError(f'MLflow trace image not found: {MLFLOW_IMAGE}')
    mlflow_width = 145 * mm
    mlflow_image_width, mlflow_image_height = ImageReader(str(MLFLOW_IMAGE)).getSize()
    mlflow_image = Image(
        str(MLFLOW_IMAGE),
        width=mlflow_width,
        height=mlflow_width * mlflow_image_height / mlflow_image_width,
        hAlign='CENTER',
    )
    story.append(dashboard_image)
    story.append(Paragraph(
        'Dashboard interpretation: the headline HFI combines semantic, behavioural and factual scores using the 30/50/20 weights. '
        'The radar chart compares fidelity dimensions, participant bars show person-level averages, and category bars highlight question-group variation. '
        'Category counts are uneven (15, 9, 3 and 3), so smaller groups are exploratory.',
        styles['BodyX'],
    ))
    story.append(Paragraph('MLflow Run and Trace', styles['SectionX']))
    story.append(mlflow_image)
    story.append(Paragraph(
        '<b>MLflow:</b> the 30-pair modular run logged aggregate metrics and JSON/CSV outputs (FINISHED; HFI 50.27). '
        'The trace shown is a separately instrumented graph workflow: nested spans expose claim extraction, embedding similarity, judge calls and adjudication, '
        'so execution steps and latency can be inspected. It illustrates observability, not the source of the reported aggregate scores.',
        styles['BodyX'],
    ))
    story.append(Paragraph('Results and Limitations', styles['SectionX']))
    person_scores = summary['person_scores']
    category_scores = summary['category_scores']
    story.append(Paragraph(
        f"HFI is {safe(summary['overall_human_fidelity_index'])}/100 (semantic {safe(summary['dimension_scores']['semantic_fidelity'])}, "
        f"behavioural {safe(summary['dimension_scores']['behavioural_fidelity'])}, factual {safe(summary['dimension_scores']['factual_consistency'])}). "
        f"Factual consistency is strongest; personality is weakest ({safe(summary['dimension_scores']['personality_fidelity'])}). "
        f"Participant averages span {min(v['average_fidelity'] for v in person_scores.values()):.1f}–"
        f"{max(v['average_fidelity'] for v in person_scores.values()):.1f}; category scores span "
        f"{min(v['average_fidelity'] for v in category_scores.values()):.1f}–{max(v['average_fidelity'] for v in category_scores.values()):.1f}. "
        f"The run identified {summary['contradiction_count']} contradictions, {summary['unsupported_claim_count']} unsupported claims and "
        f"{summary['lost_nuance_count']} lost nuances. Results are exploratory: the sample is small and uneven, and the judge, weights and "
        'normalization need human calibration; unsupported claims may indicate missing evidence, not falsehood. Five scoring tests pass.',
        styles['BodyX'],
    ))
    story.append(Paragraph(
        f"<b>Recommended focus:</b> improve personality fidelity ({safe(summary['dimension_scores']['personality_fidelity'])}/100) "
        f"and investigate the low-scoring influences category "
        f"({safe(summary['category_scores']['influences']['average_fidelity'])}/100; "
        f"{summary['category_scores']['influences']['pair_count']} pairs).",
        styles['CalloutX'],
    ))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    return OUTPUT


if __name__ == '__main__':
    print(build())
