from __future__ import annotations

import ast
import csv
import json
from collections import Counter
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'deliverables'


def load_results() -> tuple[list[dict], dict]:
    with (DATA_DIR / 'llm_judge_results.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((DATA_DIR / 'llm_judge_summary.json').read_text(encoding='utf-8'))
    for row in rows:
        for key in [
            'overall_score', 'llm_score', 'semantic_score', 'confidence',
            'factual_coverage', 'stance_consistency', 'specificity',
            'persona_consistency', 'style_consistency', 'hallucination', 'contradiction',
        ]:
            row[key] = float(row[key])
        row['target_context'] = ast.literal_eval(row['target_context'])
    return rows, summary


def mean(values):
    return round(sum(values) / len(values), 1) if values else 0.0


def make_report(rows: list[dict], summary: dict) -> Path:
    output = DATA_DIR / 'technical_report.pdf'
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportTitle', parent=styles['Title'], fontName='Helvetica-Bold', fontSize=19, leading=21, textColor=colors.HexColor('#18384A'), spaceAfter=6))
    styles.add(ParagraphStyle(name='Section', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=11.5, leading=13.5, textColor=colors.HexColor('#18384A'), spaceBefore=5, spaceAfter=3))
    styles.add(ParagraphStyle(name='BodySmall', parent=styles['BodyText'], fontSize=8.4, leading=10.5, textColor=colors.HexColor('#223039'), spaceAfter=3))
    styles.add(ParagraphStyle(name='Caption', parent=styles['BodyText'], fontSize=7.5, leading=9, textColor=colors.HexColor('#667680')))

    def header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 7.5)
        canvas.setFillColor(colors.HexColor('#667680'))
        canvas.drawRightString(A4[0] - 15*mm, 10*mm, f'RB GenAI Evaluation | Confidential | {doc.page}')
        canvas.restoreState()

    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=15*mm, rightMargin=15*mm, topMargin=12*mm, bottomMargin=15*mm)
    story = []

    story.append(Paragraph('Evaluating Human-Simulation Fidelity', styles['ReportTitle']))
    story.append(Paragraph('Technical report | Hybrid LLM-as-judge, semantic similarity, and human-simulation analysis', styles['Caption']))
    story.append(Spacer(1, 3*mm))

    story.append(Paragraph('Executive Summary', styles['Section']))
    story.append(Paragraph(
        f"Across 30 paired answers, the current simulation achieved an overall fidelity score of <b>{summary['overall_fidelity']:.2f}/100</b>. "
        f"Scores by participant were C: {summary['person_scores']['c_human']:.2f}, G: {summary['person_scores']['g_human']:.2f}, and S: {summary['person_scores']['s_human']:.2f}. "
        "The findings indicate moderate alignment overall, with stronger performance in brand loyalty and weaker fidelity in influences and shopping behavior.",
        styles['BodySmall'],
    ))

    story.append(Paragraph('Evaluation Concept', styles['Section']))
    concept_data = [
        ['Component', 'What it measures', 'Role'],
        ['Claim extraction', 'Explicit preferences, brands, channels, reasons, constraints', 'Creates auditable human evidence'],
        ['Fidelity judge', 'Coverage, stance, specificity, persona and style', 'Primary semantic and behavioral judgment'],
        ['Grounding judge', 'Unsupported claims and direct contradictions', 'Identifies hallucination and contradiction'],
        ['Adjudicator', 'Reconciles specialist judge outputs', 'Produces the final 0–5 dimensions'],
        ['Cosine similarity', 'Embedding-level semantic closeness', '20% secondary similarity signal'],
    ]
    table = Table(concept_data, colWidths=[35*mm, 82*mm, 42*mm], repeatRows=1)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#18384A')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 7.4),
        ('LEADING', (0,0), (-1,-1), 9),
        ('GRID', (0,0), (-1,-1), 0.25, colors.HexColor('#AAB6BC')),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('ROWBACKGUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#EDF2F4')]),
    ]))
    story.append(table)

    story.append(Paragraph('Scoring and Aggregation', styles['Section']))
    story.append(Paragraph(
        'The adjudicated LLM dimensions are weighted: factual coverage 20%, stance consistency 20%, specificity 15%, persona consistency 15%, style consistency 10%, hallucination resistance 10%, and contradiction resistance 10%. '
        'The final pair score is 80% adjudicated LLM score and 20% sentence-embedding cosine similarity. Scores are 0–100, with 0–5 dimensions converted to the final scale. '
        'Target-segment work/travel evidence is qualitative and excluded from the numeric score.',
        styles['BodySmall'],
    ))

    story.append(Paragraph('Category and Persona Results', styles['Section']))
    category_data = [['Category', 'Pairs', 'Fidelity']]
    category_counts = Counter(r['authoritative_category'] for r in rows)
    for category in ['brand loyalty', 'influences', 'product preferences', 'shopping behavior']:
        category_data.append([category.title(), str(category_counts[category]), f"{summary['category_scores'][category]:.2f}"])
    person_data = [['Person', 'Fidelity', 'Target evidence']]
    target_by_person = {'c_human': Counter(), 'g_human': Counter(), 's_human': Counter()}
    for r in rows:
        target_by_person[r['person_id']][r['target_context']['evidence_level']] += 1
    for person in ['c_human', 'g_human', 's_human']:
        tc = target_by_person[person]
        person_data.append([person, f"{summary['person_scores'][person]:.2f}", f"Explicit {tc['explicit']} | Weak {tc['weak']} | None {tc['none']}"])

    category_table = Table(category_data, colWidths=[60*mm, 25*mm, 38*mm])
    category_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#18384A')), ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'), ('FONTSIZE', (0,0), (-1,-1), 7.5),
        ('GRID', (0,0), (-1,-1), 0.25, colors.HexColor('#AAB6BC')), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    person_table = Table(person_data, colWidths=[38*mm, 32*mm, 53*mm])
    person_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#18384A')), ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'), ('FONTSIZE', (0,0), (-1,-1), 7.5),
        ('GRID', (0,0), (-1,-1), 0.25, colors.HexColor('#AAB6BC')), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(category_table)
    story.append(Spacer(1, 2*mm))
    story.append(person_table)

    story.append(PageBreak())

    story.append(Paragraph('Observed Strengths and Failures', styles['ReportTitle']))
    story.append(Paragraph('Lowest-fidelity examples', styles['Section']))
    worst = sorted(rows, key=lambda r: r['overall_score'])[:5]
    for r in worst:
        human = r['human_answer'].strip().replace('\n', ' ')[:150]
        ai = r['ai_answer'].strip().replace('\n', ' ')[:150]
        story.append(Paragraph(
            f"• <b>{r['person_id']} | {r['authoritative_category']} | {r['overall_score']:.1f}/100</b>. "
            f"Human: “{human}{'...' if len(r['human_answer']) > 150 else ''}” AI: “{ai}{'...' if len(r['ai_answer']) > 150 else ''}”",
            styles['BodySmall'],
        ))

    story.append(Paragraph('Target-Segment Interpretation', styles['Section']))
    story.append(Paragraph(
        'The source dataset describes the participants as young business professionals with demanding lifestyles, but the 30 answer pairs contain limited direct work or travel evidence. '
        'Target-context analysis found 26 none, 3 weak, and 1 explicit cases. The explicit case is pair 9 (G), where the human distinguishes home and travel packaging. '
        'This is a qualitative lens, not a demographic membership or fidelity criterion.',
        styles['BodySmall'],
    ))

    story.append(Paragraph('Strengths and Limitations', styles['Section']))
    story.append(Paragraph(
        '<b>Strengths:</b> Reproducible pair-level evidence, specialist reasoning, explicit hallucination and contradiction fields, person/category cuts, and MLflow traceability. '
        '<b>Scope and limitations:</b> Persona profiles cover only the 3 humans in this 30-pair subset, with 10 human answers per persona. This is not a profile of all humans in the full simulation population. One answer set per persona, only 30 pairs, no human-calibrated judge labels, no inter-rater agreement, limited category sample sizes, and no repeated judgments for uncertainty. '
        'Cosine similarity captures semantic closeness but does not prove factual correctness.',
        styles['BodySmall'],
    ))

    story.append(Paragraph('Implications and Next Steps', styles['Section']))
    story.append(Paragraph(
        'The result should be interpreted as moderate, directional alignment rather than validated persona accuracy. Before commercial use, manually label a representative 10–15 pair calibration set, measure human–LLM agreement, and run repeated judgments for low-confidence cases. '
        'Expand the study beyond 30 pairs, collect explicit work/travel context, and compare category and persona performance with confidence intervals. '
        'The practical decision is to improve grounding and persona consistency before using simulations for market-sensitive decisions.',
        styles['BodySmall'],
    ))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    return output


if __name__ == '__main__':
    rows, summary = load_results()
    path = make_report(rows, summary)
    print(path)
