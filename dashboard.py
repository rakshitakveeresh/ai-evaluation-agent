from __future__ import annotations

from pathlib import Path
import ast
import json

import matplotlib.pyplot as plt
import numpy as np
import mlflow

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'RB_GenAI_Datatest.xlsx'
OUTPUT_DIR = ROOT / 'deliverables'


def mean(values):
    return round(sum(values) / len(values), 2) if values else 0.0


def load_all_questions() -> list[str]:
    from openpyxl import load_workbook
    workbook = load_workbook(DATA_PATH, read_only=True, data_only=True)
    rows = list(workbook['answer_pairs'].iter_rows(values_only=True))
    headers = list(rows[0])
    question_index = headers.index('question')
    return list(dict.fromkeys(row[question_index] for row in rows[1:]))


def generate(results: list[dict], summary: dict) -> dict:
    def is_valid(row):
        value = row.get('evaluation_error', False)
        if isinstance(value, str):
            return value.strip().lower() in ('false', '0', '')
        return not bool(value)

    numeric_fields = [
        'overall_score', 'semantic_cosine', 'semantic_score',
        'factual_coverage', 'stance_consistency', 'specificity',
        'persona_consistency', 'style_consistency', 'hallucination',
        'contradiction', 'confidence', 'llm_score',
    ]
    normalized_results = []
    for original in results:
        row = dict(original)
        for field in numeric_fields:
            if field in row:
                try:
                    row[field] = float(row[field])
                except (TypeError, ValueError):
                    row[field] = 0.0
        normalized_results.append(row)

    valid = [r for r in normalized_results if is_valid(r)]
    dashboard_dir = OUTPUT_DIR / 'dashboard'
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    dimensions = [
        ('Factual', 'factual_coverage'),
        ('Stance', 'stance_consistency'),
        ('Specificity', 'specificity'),
        ('Persona', 'persona_consistency'),
        ('Style', 'style_consistency'),
        ('Accuracy', 'contradiction'),
    ]
    radar_values = [mean([r[field] for r in valid]) for _, field in dimensions]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), subplot_kw={'projection': 'polar'})
    labels = [label for label, _ in dimensions]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    radar_values_closed = radar_values + radar_values[:1]
    angles_closed = angles + angles[:1]
    ax.plot(angles_closed, radar_values_closed, color='#2A5C84', linewidth=2)
    ax.fill(angles_closed, radar_values_closed, color='#2A5C84', alpha=0.22)
    ax.set_xticks(angles, labels)
    ax.set_ylim(0, 5)
    ax.set_title('Six evaluation dimensions', pad=18, fontweight='bold')
    radar_path = dashboard_dir / 'radar_dimensions.png'
    fig.tight_layout(pad=1.0)
    fig.savefig(radar_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    person_order = ['c_human', 's_human', 'g_human']
    persons = [person for person in person_order if person in summary['person_scores']]
    person_values = [summary['person_scores'][person] for person in persons]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(persons, person_values, color=['#2A5C84', '#D97745', '#3F7D67'])
    ax.set_ylim(0, 100)
    ax.set_ylabel('Overall fidelity / 100')
    ax.set_title('Fidelity by participant', fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    for bar, value in zip(bars, person_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
    bar_path = dashboard_dir / 'participant_scores.png'
    fig.tight_layout()
    fig.savefig(bar_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    evidence_counts = {'none': 0, 'weak': 0, 'explicit': 0}
    for row in valid:
        try:
            target_context = json.loads(row['target_context'])
        except (KeyError, json.JSONDecodeError, TypeError):
            try:
                target_context = ast.literal_eval(row['target_context'])
            except (KeyError, SyntaxError, ValueError):
                target_context = {}
        evidence_level = target_context.get('evidence_level', 'none')
        if evidence_level in evidence_counts:
            evidence_counts[evidence_level] += 1

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    evidence_labels = ['None', 'Weak', 'Explicit']
    evidence_values = [evidence_counts['none'], evidence_counts['weak'], evidence_counts['explicit']]
    evidence_bars = ax.bar(
        evidence_labels,
        evidence_values,
        color=['#A8B3B7', '#D97745', '#3F7D67'],
    )
    ax.set_ylim(0, max(evidence_values + [1]))
    ax.set_ylabel('Number of pairs')
    ax.set_title('Target-segment evidence in answers', fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    for bar, value in zip(evidence_bars, evidence_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                str(value), ha='center', va='bottom', fontweight='bold')
    target_context_path = dashboard_dir / 'target_context_evidence.png'
    fig.tight_layout()
    fig.savefig(target_context_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    context_persons = ['c_human', 's_human', 'g_human']
    context_counts = {
        person: {'none': 0, 'weak': 0, 'explicit': 0}
        for person in context_persons
    }
    for row in valid:
        person = row['person_id']
        try:
            target_context = json.loads(row['target_context'])
        except (KeyError, json.JSONDecodeError, TypeError):
            try:
                target_context = ast.literal_eval(row['target_context'])
            except (KeyError, SyntaxError, ValueError):
                target_context = {}
        evidence_level = target_context.get('evidence_level', 'none')
        if person in context_counts and evidence_level in context_counts[person]:
            context_counts[person][evidence_level] += 1

    context_persons = [person for person in context_persons if person in summary['person_scores']]
    context_none = [context_counts[person]['none'] for person in context_persons]
    context_weak = [context_counts[person]['weak'] for person in context_persons]
    context_explicit = [context_counts[person]['explicit'] for person in context_persons]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(context_persons))
    ax.bar(x, context_none, label='None', color='#A8B3B7')
    ax.bar(x, context_weak, bottom=context_none, label='Weak', color='#D97745')
    weak_totals = np.array(context_none) + np.array(context_weak)
    ax.bar(x, context_explicit, bottom=weak_totals, label='Explicit', color='#3F7D67')
    ax.set_xticks(x, context_persons)
    ax.set_ylabel('Number of answers')
    ax.set_title('Target-context evidence by participant', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    person_context_path = dashboard_dir / 'person_target_context.png'
    fig.tight_layout()
    fig.savefig(person_context_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    all_questions = load_all_questions()
    heatmap_persons = ['c_human', 's_human', 'g_human']
    heatmap = np.full((len(all_questions), len(heatmap_persons)), np.nan)
    for row in valid:
        question_index = all_questions.index(row['question'])
        person_index = heatmap_persons.index(row['person_id'])
        heatmap[question_index, person_index] = row['overall_score']

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    masked = np.ma.masked_invalid(heatmap)
    image = ax.imshow(masked, cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')
    ax.set_xticks(range(len(heatmap_persons)), heatmap_persons)
    ax.set_yticks(range(len(all_questions)), [f'Q{i+1}' for i in range(len(all_questions))])
    ax.set_title('Question-level fidelity heatmap', pad=8, fontweight='bold')
    ax.set_xlabel('Participant')
    ax.set_ylabel('Question')
    for person_index in range(len(heatmap_persons)):
        for question_index in range(len(all_questions)):
            value = heatmap[question_index, person_index]
            if np.isfinite(value):
                ax.text(person_index, question_index, f'{value:.0f}', ha='center', va='center', fontsize=7)
    heatmap_path = dashboard_dir / 'question_heatmap.png'
    fig.colorbar(image, ax=ax, label='Fidelity / 100', fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    distortion_examples = sorted(valid, key=lambda r: r['overall_score'])[:5]
    if valid:
        overall = summary['overall_fidelity']
        best_person = max(summary['person_scores'], key=summary['person_scores'].get)
        best_category = max(summary['category_scores'], key=summary['category_scores'].get)
    else:
        overall = '--'
        best_person = '--'
        best_category = '--'

    html_rows = ''
    for row in distortion_examples:
        human = row['human_answer'].replace('&', '&amp;').replace('<', '&lt;')[:220]
        ai = row['ai_answer'].replace('&', '&amp;').replace('<', '&lt;')[:220]
        html_rows += f'''<tr>
<td><strong>{row['person_id']}</strong><br><small>{row['authoritative_category']}</small></td>
<td>{human}{'...' if len(row['human_answer']) > 220 else ''}</td>
<td>{ai}{'...' if len(row['ai_answer']) > 220 else ''}</td>
<td><strong>{row['overall_score']:.1f}</strong></td>
</tr>'''

    total_evaluated = len(valid)
    coverage_label = 'Probe' if len(valid) < 30 else 'Full dataset'
    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Human Simulation Fidelity Dashboard</title>
<style>
body {{ margin:0; font-family:Arial,sans-serif; background:#F4F7F7; color:#223039; }}
header {{ background:#18384A; color:white; padding:14px 24px; }}
header h1 {{ margin:0; font-size:26px; }}
header p {{ margin:6px 0 0; color:#CBD8DE; }}
main {{ max-width:820px; margin:auto; padding:16px; }}
.kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-bottom:10px; }}
.card {{ background:white; border:1px solid #DDE5E7; border-radius:6px; padding:8px; }}
.kpi strong {{ display:block; font-size:29px; color:#18384A; }}
.kpi span {{ color:#667680; font-size:13px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
.chart-card img {{ width:100%; height:190px; object-fit:contain; }}
.full .chart-card img,.chart-card.full img {{ height:220px; }}
.full {{ grid-column:1/-1; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th,td {{ border-bottom:1px solid #E4EAEC; padding:10px; text-align:left; vertical-align:top; }}
th {{ background:#EDF2F4; }}
.note {{ color:#667680; font-size:12px; }}
@media(max-width:800px) {{ .kpis {{ grid-template-columns:1fr 1fr; }} .grid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header><h1>Human Simulation Fidelity Dashboard</h1><p>{coverage_label} | {total_evaluated} of 30 pairs evaluated</p></header>
<main>
<section class="kpis">
<div class="card kpi"><strong>{overall if isinstance(overall, str) else f'{overall:.1f}'}</strong><span>Overall fidelity score</span></div>
<div class="card kpi"><strong>{best_person}</strong><span>Best-performing participant</span></div>
<div class="card kpi"><strong>{best_category}</strong><span>Best-performing category</span></div>
<div class="card kpi"><strong>{evidence_counts['explicit']} / {len(valid)}</strong><span>Pairs with explicit target-segment evidence</span></div>
</section>
<section class="grid">
<div class="card chart-card"><img src="dashboard/radar_dimensions.png" alt="Radar chart"></div>
<div class="card chart-card"><img src="dashboard/participant_scores.png" alt="Participant bars"></div>
<div class="card chart-card"><img src="dashboard/person_target_context.png" alt="Target-segment evidence by participant"></div>
<div class="card chart-card"><img src="dashboard/question_heatmap.png" alt="Question heatmap"></div>
<div class="card full"><h2>Distortion analysis</h2><p class="note">Lowest-scoring examples currently available. Missing heatmap cells have not been evaluated.</p><table><thead><tr><th>Participant</th><th>Human answer</th><th>AI answer</th><th>Score</th></tr></thead><tbody>{html_rows}</tbody></table></div>
</section>
</main>
</body>
</html>'''

    html_path = OUTPUT_DIR / 'dashboard.html'
    html_path.write_text(html, encoding='utf-8')
    if mlflow.active_run() is not None:
        mlflow.log_artifact(str(html_path), 'dashboard')
        mlflow.log_artifact(str(dashboard_dir), 'dashboard')

    return {
        'html': str(html_path),
        'radar': str(radar_path),
        'participant_bars': str(bar_path),
        'heatmap': str(heatmap_path),
        'target_context': str(target_context_path),
        'person_target_context': str(person_context_path),
    }
