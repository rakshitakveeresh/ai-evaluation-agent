from __future__ import annotations

import ast
import json
import re


def extract_claims_human_reference(answer: str) -> list[str]:
    """Deterministic fallback claim extractor; used when LLM claim extraction is unavailable."""
    text = re.sub(r'\s+', ' ', str(answer)).strip()
    clauses = re.split(r'(?<=[.!?])\s+|\s+(?:but|however|although|and|because|as)\s+', text)
    claims = []
    for clause in clauses:
        clause = clause.strip(' ,;')
        if len(clause) >= 12:
            claims.append(clause)
    return claims[:20]


def normalize_claim_classification(llm_judge: dict) -> dict:
    contradictions = llm_judge.get('contradictions', []) if isinstance(llm_judge, dict) else []
    unsupported = llm_judge.get('unsupported_claims', []) if isinstance(llm_judge, dict) else []
    lost = llm_judge.get('lost_nuances', []) if isinstance(llm_judge, dict) else []

    contradictions = [str(item) for item in contradictions if str(item).strip()] 
    unsupported = [str(item) for item in unsupported if str(item).strip()]
    lost = [str(item) for item in lost if str(item).strip()] 

    return {
        'contradictions': contradictions,
        'unsupported_claims': unsupported,
        'lost_nuances': lost,
        'contradiction_count': len(contradictions),
        'unsupported_claim_count': len(unsupported),
        'lost_nuance_count': len(lost),
    }


def calculate_claim_rates(llm_judge: dict, ai_claim_count: int | None = None) -> dict:
    claim = normalize_claim_classification(llm_judge)
    denominator = max(1, int(ai_claim_count or 1))
    contradiction_rate = claim['contradiction_count'] / denominator
    unsupported_rate = claim['unsupported_claim_count'] / denominator
    return {
        **claim,
        'ai_claim_denominator': denominator,
        'contradiction_rate': round(contradiction_rate, 4),
        'unsupported_claim_rate': round(unsupported_rate, 4),
    }
