from __future__ import annotations

import math


def normalize_dimension(score: float | int | None, scale: int = 4) -> float:
    if score is None:
        return float('nan')
    score = max(0.0, min(float(scale), float(score)))
    return round(score / scale * 100.0, 2)


def normalized_semantic_metric(value: float | None) -> float:
    if value is None:
        return float('nan')
    value = max(0.0, min(1.0, float(value)))
    return round(value * 100.0, 2)


def calculate_pair_score(
    semantic_metrics: dict,
    llm_judge: dict,
    claim_metrics: dict,
    weights: dict | None = None,
    semantic_metric_weights: dict | None = None,
) -> dict:
    weights = weights or {
        'semantic_fidelity': 0.30,
        'behavioural_individual_fidelity': 0.50,
        'factual_consistency': 0.20,
    }

    semantic_values = {
        'cosine_similarity_100': semantic_metrics.get('cosine_similarity_100'),
        'bertscore_f1': semantic_metrics.get('bertscore_f1'),
        'bleurt_score_100': semantic_metrics.get('bleurt_score_100'),
        'moverscore_score_100': semantic_metrics.get('moverscore_score_100'),
    }
    configured_metric_weights = semantic_metric_weights or {}
    available_semantic = []
    for name, value in semantic_values.items():
        metric_weight = float(configured_metric_weights.get(name, 1.0))
        if metric_weight < 0:
            raise ValueError(f'Semantic metric weight cannot be negative: {name}')
        if value is not None and math.isfinite(float(value)) and metric_weight > 0:
            available_semantic.append((float(value), metric_weight))
    total_metric_weight = sum(weight for _, weight in available_semantic)
    semantic_fidelity = (
        sum(value * weight for value, weight in available_semantic) / total_metric_weight
        if total_metric_weight
        else None
    )

    llm_available = llm_judge and llm_judge.get('status') != 'unavailable'
    behavioural_dimensions = []
    preference_fidelity = None
    personality_fidelity = None
    contextual_fidelity = None
    expressive_fidelity = None

    if llm_available:
        behavioural_dimensions = [
            normalize_dimension(llm_judge.get('behavioural_alignment')),
            normalize_dimension(llm_judge.get('preference_alignment')),
            normalize_dimension(llm_judge.get('personality_alignment')),
            normalize_dimension(llm_judge.get('contextual_alignment')),
        ]
        preference_fidelity = normalize_dimension(llm_judge.get('preference_alignment'))
        personality_fidelity = normalize_dimension(llm_judge.get('personality_alignment'))
        contextual_fidelity = normalize_dimension(llm_judge.get('contextual_alignment'))
        expressive_fidelity = normalize_dimension(llm_judge.get('expressive_alignment'))

    behavioural_fidelity = sum(behavioural_dimensions) / len(behavioural_dimensions) if behavioural_dimensions else None

    contradictions = claim_metrics.get('contradiction_count', 0)
    unsupported = claim_metrics.get('unsupported_claim_count', 0)
    denominator = max(1, claim_metrics.get('ai_claim_denominator', 1))
    contradiction_penalty = float(claim_metrics.get('contradiction_penalty', 2.0))
    unsupported_penalty = float(claim_metrics.get('unsupported_claim_penalty', 1.0))
    total_penalty = contradiction_penalty + unsupported_penalty
    weighted_errors = (
        (contradiction_penalty * contradictions + unsupported_penalty * unsupported)
        / (total_penalty * denominator)
        if total_penalty > 0
        else 0.0
    )
    factual_consistency = max(0.0, 100.0 * (1.0 - weighted_errors))

    components_available = all(v is not None for v in [semantic_fidelity, behavioural_fidelity, factual_consistency])
    overall = None
    if components_available:
        overall = round(
            weights['semantic_fidelity'] * semantic_fidelity
            + weights['behavioural_individual_fidelity'] * behavioural_fidelity
            + weights['factual_consistency'] * factual_consistency,
            2,
        )

    return {
        'overall_human_fidelity_index': overall,
        'semantic_fidelity': round(semantic_fidelity, 2) if semantic_fidelity is not None else None,
        'behavioural_fidelity': round(behavioural_fidelity, 2) if behavioural_fidelity is not None else None,
        'preference_fidelity': preference_fidelity,
        'personality_fidelity': personality_fidelity,
        'contextual_fidelity': contextual_fidelity,
        'expressive_fidelity': expressive_fidelity,
        'factual_consistency': round(factual_consistency, 2),
        'contradiction_rate': claim_metrics.get('contradiction_rate'),
        'unsupported_claim_rate': claim_metrics.get('unsupported_claim_rate'),
        'contradiction_count': contradictions,
        'unsupported_claim_count': unsupported,
        'lost_nuance_count': claim_metrics.get('lost_nuance_count', 0),
        'incomplete': not components_available,
        'missing_components': [] if components_available else ['llm_judge' if not llm_available else 'semantic_metrics'],
    }
