from __future__ import annotations

import statistics
import pandas as pd


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def aggregate(df: pd.DataFrame) -> dict:
    overall = mean(df['overall_human_fidelity_index'].tolist())
    dimensions = [
        'semantic_fidelity', 'behavioural_fidelity', 'preference_fidelity',
        'personality_fidelity', 'contextual_fidelity', 'expressive_fidelity',
        'factual_consistency',
    ]

    person_scores = {}
    for person, group in df.groupby('person_id'):
        person_scores[str(person)] = {
            'average_fidelity': mean(group['overall_human_fidelity_index'].tolist()),
            'strongest_dimension': strongest_dimension(group, dimensions),
            'weakest_dimension': weakest_dimension(group, dimensions),
            'contradiction_count': int(group['contradiction_count'].sum()),
            'unsupported_claim_count': int(group['unsupported_claim_count'].sum()),
            'lost_nuance_count': int(group['lost_nuance_count'].sum()),
        }

    category_scores = {}
    for category, group in df.groupby('question_category'):
        category_scores[str(category)] = {
            'average_fidelity': mean(group['overall_human_fidelity_index'].tolist()),
            'pair_count': len(group),
            'strongest_dimension': strongest_dimension(group, dimensions),
            'weakest_dimension': weakest_dimension(group, dimensions),
        }

    return {
        'n_pairs': len(df),
        'overall_human_fidelity_index': overall,
        'dimension_scores': {
            dimension: mean(df[dimension].tolist())
            for dimension in dimensions
        },
        'contradiction_count': int(df['contradiction_count'].sum()),
        'unsupported_claim_count': int(df['unsupported_claim_count'].sum()),
        'lost_nuance_count': int(df['lost_nuance_count'].sum()),
        'contradiction_rate': round(df['contradiction_count'].sum() / max(1, df['ai_claim_denominator'].sum()), 4),
        'unsupported_claim_rate': round(df['unsupported_claim_count'].sum() / max(1, df['ai_claim_denominator'].sum()), 4),
        'person_scores': person_scores,
        'category_scores': category_scores,
    }


def strongest_dimension(group: pd.DataFrame, dimensions: list[str]) -> str | None:
    values = {dimension: mean(group[dimension].tolist()) for dimension in dimensions}
    available = {key: value for key, value in values.items() if value is not None}
    return max(available, key=available.get) if available else None


def weakest_dimension(group: pd.DataFrame, dimensions: list[str]) -> str | None:
    values = {dimension: mean(group[dimension].tolist()) for dimension in dimensions}
    available = {key: value for key, value in values.items() if value is not None}
    return min(available, key=available.get) if available else None
