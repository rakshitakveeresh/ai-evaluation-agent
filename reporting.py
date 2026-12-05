from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / 'deliverables'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def mean(values):
    return round(statistics.mean(values), 2) if values else 0.0


def retry_json_call(judge, system: str, prompt: str, fallback: dict) -> dict:
    import json

    for attempt in range(3):
        try:
            text = judge(system, prompt).strip()
            start = text.find('{')
            end = text.rfind('}')
            if start < 0 or end < start:
                raise ValueError('No JSON object found')
            return json.loads(text[start:end + 1])
        except Exception:
            if attempt == 2:
                return fallback
            time.sleep(0.5)
    return fallback


def summarize(results: list[dict]) -> dict:
    people = sorted(set(r['person_id'] for r in results))
    categories = sorted(set(r['authoritative_category'] for r in results))
    return {
        'n_pairs': len(results),
        'overall_fidelity': mean([r['overall_score'] for r in results if not r['evaluation_error']]),
        'evaluation_errors': sum(1 for r in results if r['evaluation_error']),
        'mean_confidence': mean([r['confidence'] for r in results if not r['evaluation_error']]),
        'mean_llm_score': mean([r['llm_score'] for r in results if not r['evaluation_error']]),
        'mean_semantic_similarity': mean([r['semantic_cosine'] for r in results if not r['evaluation_error']]),
        'person_scores': {
            person: mean([r['overall_score'] for r in results if r['person_id'] == person and not r['evaluation_error']])
            for person in people
        },
        'category_scores': {
            category: mean([r['overall_score'] for r in results if r['authoritative_category'] == category and not r['evaluation_error']])
            for category in categories
        },
        'target_context_evidence': {
            level: sum(
                1 for r in results
                if r.get('target_context', {}).get('evidence_level') == level
                and not r['evaluation_error']
            )
            for level in ['none', 'weak', 'explicit']
        },
        'target_context_by_person': {
            person: {
                level: sum(
                    1 for r in results
                    if r['person_id'] == person
                    and r.get('target_context', {}).get('evidence_level') == level
                    and not r['evaluation_error']
                )
                for level in ['none', 'weak', 'explicit']
            }
            for person in people
        },
    }


def write_results(results: list[dict], summary: dict) -> tuple[Path, Path]:
    csv_path = OUTPUT_DIR / 'llm_judge_results.csv'
    fields = list(results[0].keys()) if results else ['id', 'person_id', 'question_category', 'overall_score']
    with csv_path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    summary_path = OUTPUT_DIR / 'llm_judge_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return csv_path, summary_path


def summarize_with_llm(judge, results: list[dict], summary: dict) -> dict:
    worst = sorted(results, key=lambda r: r['overall_score'])[:5]
    payload = {
        'summary': summary,
        'lowest_pairs': [
            {
                'id': r['id'],
                'person_id': r['person_id'],
                'authoritative_category': r['authoritative_category'],
                'overall_score': r['overall_score'],
                'rationale': r['rationale'],
                'fidelity_judge': r.get('fidelity_judge', {}),
                'grounding_judge': r.get('grounding_judge', {}),
                'persona_style_judge': r.get('persona_style_judge', {}),
                'unsupported_claims': r.get('unsupported_claims', []),
                'contradictory_claims': r.get('contradictory_claims', []),
                'target_context': r.get('target_context', {}),
            }
            for r in worst
        ],
    }
    system = (
        'You summarize an evaluation report for market research leaders. '
        'Be precise, evidence-based, and concise. Return only valid JSON.'
    )
    prompt = f"""
Summarize these hybrid-evaluation results.
{json.dumps(payload, ensure_ascii=False)}

Return JSON:
{{
  "executive_summary": "two or three sentences",
  "strongest_finding": "one concise finding",
  "weakest_finding": "one concise finding",
  "common_failure_modes": ["failure 1", "failure 2", "failure 3"],
  "recommended_next_steps": ["step 1", "step 2", "step 3"]
}}
"""
    fallback = {
        'executive_summary': 'Summary could not be generated.',
        'strongest_finding': 'Not available.',
        'weakest_finding': 'Not available.',
        'common_failure_modes': [],
        'recommended_next_steps': [],
    }

    with mlflow.start_span(
        name='executive_summary',
        span_type='LLM',
    ) as span:
        span.set_inputs({'system': system, 'prompt': prompt})
        result = retry_json_call(judge, system, prompt, fallback)
        span.set_outputs(result)
        mlflow.update_current_trace(
            request_preview=prompt[:500],
            response_preview=str(result.get('executive_summary', ''))[:500],
        )
        return result
