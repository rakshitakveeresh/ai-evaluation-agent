import math

from src.scoring import normalize_dimension, calculate_pair_score


def test_matching_score_is_complete():
    llm = {
        'status': 'available',
        'behavioural_alignment': 4,
        'preference_alignment': 4,
        'personality_alignment': 4,
        'contextual_alignment': 4,
        'expressive_alignment': 4,
    }
    claims = {'contradiction_count': 0, 'unsupported_claim_count': 0, 'lost_nuance_count': 0,
              'ai_claim_denominator': 10, 'contradiction_rate': 0.0, 'unsupported_claim_rate': 0.0}
    metrics = {'cosine_similarity_100': 100.0, 'bertscore_f1': 100.0, 'bleu': 100.0, 'rougeL_f1': 100.0}
    result = calculate_pair_score(metrics, llm, claims)
    assert result['overall_human_fidelity_index'] == 100.0


def test_contradiction_penalty_reduces_factual_consistency():
    llm = {'status': 'available', 'behavioural_alignment': 2, 'preference_alignment': 2,
           'personality_alignment': 2, 'contextual_alignment': 2, 'expressive_alignment': 2}
    claims = {'contradiction_count': 2, 'unsupported_claim_count': 0, 'lost_nuance_count': 0,
              'ai_claim_denominator': 10, 'contradiction_rate': 0.2, 'unsupported_claim_rate': 0.0}
    metrics = {'cosine_similarity_100': 80.0, 'bertscore_f1': 80.0, 'bleu': 80.0, 'rougeL_f1': 80.0}
    result = calculate_pair_score(metrics, llm, claims)
    assert result['factual_consistency'] < 90.0


def test_missing_llm_marks_incomplete():
    llm = {'status': 'unavailable'}
    claims = {'contradiction_count': 0, 'unsupported_claim_count': 0, 'lost_nuance_count': 0,
              'ai_claim_denominator': 10, 'contradiction_rate': 0.0, 'unsupported_claim_rate': 0.0}
    metrics = {'cosine_similarity_100': 80.0, 'bertscore_f1': 80.0, 'bleu': 80.0, 'rougeL_f1': 80.0}
    result = calculate_pair_score(metrics, llm, claims)
    assert result['incomplete'] is True
    assert result['overall_human_fidelity_index'] is None


def test_only_four_selected_metrics_contribute_to_semantic_fidelity():
    llm = {
        'status': 'available',
        'behavioural_alignment': 4,
        'preference_alignment': 4,
        'personality_alignment': 4,
        'contextual_alignment': 4,
        'expressive_alignment': 4,
    }
    claims = {'contradiction_count': 0, 'unsupported_claim_count': 0,
              'ai_claim_denominator': 1, 'contradiction_rate': 0.0,
              'unsupported_claim_rate': 0.0}
    metrics = {
        'cosine_similarity_100': 100.0,
        'bertscore_f1': 80.0,
        'bleurt_score_100': 40.0,
        'moverscore_score_100': 0.0,
        'bleu': 100.0,
        'rougeL_f1': 0.0,
    }

    result = calculate_pair_score(
        metrics,
        llm,
        claims,
        semantic_metric_weights={
            'cosine_similarity_100': 0.25,
            'bertscore_f1': 0.25,
            'bleurt_score_100': 0.25,
            'moverscore_score_100': 0.25,
        },
    )

    assert result['semantic_fidelity'] == 55.0


def test_expressive_alignment_is_not_part_of_behavioural_fidelity():
    llm = {
        'status': 'available',
        'behavioural_alignment': 4,
        'preference_alignment': 4,
        'personality_alignment': 4,
        'contextual_alignment': 4,
        'expressive_alignment': 0,
    }
    claims = {'contradiction_count': 0, 'unsupported_claim_count': 0,
              'ai_claim_denominator': 1}
    metrics = {
        'cosine_similarity_100': 100.0,
        'bertscore_f1': 100.0,
        'bleurt_score_100': 100.0,
        'moverscore_score_100': 100.0,
    }

    result = calculate_pair_score(metrics, llm, claims)

    assert result['behavioural_fidelity'] == 100.0
    assert result['expressive_fidelity'] == 0.0
