from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TypedDict

import mlflow
from mlflow.tracing.destination import MlflowExperimentLocation
import numpy as np
from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from openpyxl import load_workbook

import dashboard
import reporting

load_dotenv(Path(__file__).resolve().parent / '.env')

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'RB_GenAI_Datatest.xlsx'
class EvaluationState(TypedDict, total=False):
    pair: dict
    category: dict
    extraction: dict
    semantic: dict
    primary_judge: dict
    critic_judge: dict
    fidelity_judge: dict
    grounding_judge: dict
    persona_style_judge: dict
    target_context: dict
    persona_profile: dict
    final_score: dict


_embedding_model = None


def load_pairs(limit: int | None = None) -> list[dict]:
    workbook = load_workbook(DATA_PATH, read_only=True, data_only=True)
    rows = list(workbook['answer_pairs'].iter_rows(values_only=True))
    headers = list(rows[0])
    all_pairs = []

    for row in rows[1:]:
        pair = dict(zip(headers, row))
        pair['human_answers'] = str(pair['human_answers'] or '')
        pair['ai_answers'] = str(pair['ai_answers'] or '')
        all_pairs.append(pair)

    person_answers = {}
    for pair in all_pairs:
        person_answers.setdefault(pair['person_id'], []).append(pair['human_answers'])

    profiles = build_persona_profiles(person_answers)
    pairs = all_pairs if limit is None else all_pairs[:limit]
    for pair in pairs:
        pair['persona_profile'] = profiles[pair['person_id']]

    return pairs


def build_persona_profiles(person_answers: dict[str, list[str]]) -> dict[str, dict]:
    profiles = {}
    for person_id, answers in person_answers.items():
        text = '\n'.join(f'{index}. {answer}' for index, answer in enumerate(answers, 1))
        normalized = text.lower()
        profiles[person_id] = {
            'answer_count': len(answers),
            'preferences': [],
            'brands_or_products': [],
            'channels': [],
            'constraints': [],
            'style_traits': [],
            'source_answers': answers,
        }

        if any(term in normalized for term in ['afford', 'price', 'discount', 'cost', 'cheap', 'budget']):
            profiles[person_id]['constraints'].append('price and affordability matter')
        if any(term in normalized for term in ['convenient', 'flexibility', 'time-efficient', 'efficient', 'easy']):
            profiles[person_id]['constraints'].append('convenience and efficiency matter')
        if 'korean' in normalized or 'axis-y' in normalized or 'beauty of joseon' in normalized:
            profiles[person_id]['brands_or_products'].append('uses Korean skincare brands')
        if 'minimalistic' in normalized or 'minimalistic design' in normalized:
            profiles[person_id]['style_traits'].append('prefers minimalistic design')
        if 'sustainable' in normalized or 'natural' in normalized or 'ingredients' in normalized:
            profiles[person_id]['constraints'].append('ingredients and transparency matter')
        if 'online' in normalized:
            profiles[person_id]['channels'].append('uses online shopping')
        if 'supermarket' in normalized or 'grocery' in normalized or 'drugstore' in normalized:
            profiles[person_id]['channels'].append('uses physical retail')

    return profiles


def openai_chat(model: str, system: str, prompt: str, temperature: float = 0.1) -> str:
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise RuntimeError('OPENAI_API_KEY is not set')

    body = json.dumps({
        'model': model,
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': prompt},
        ],
        'temperature': temperature,
        'response_format': {'type': 'json_object'},
    }).encode('utf-8')

    request = urllib.request.Request(
        'https://api.openai.com/v1/chat/completions',
        data=body,
        headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'},
        method='POST',
    )

    with mlflow.start_span(
        name='openai_chat',
        span_type='LLM',
        attributes={'model': model, 'temperature': temperature},
    ) as span:
        span.set_inputs({'system': system, 'prompt': prompt})
        mlflow.update_current_trace(
            request_preview=prompt[:500],
            response_preview='OpenAI judge response',
            tags={'provider': 'openai', 'model': model},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            error_body = error.read().decode('utf-8', errors='replace')
            span.set_status('ERROR')
            span.record_exception(error)
            if error.code == 401:
                raise RuntimeError('OpenAI authentication failed (HTTP 401). Check OPENAI_API_KEY in .env.') from error
            raise RuntimeError(f'OpenAI request failed (HTTP {error.code}): {error_body[:300]}') from error

        content = payload['choices'][0]['message']['content']
        span.set_outputs({'response': content})
        mlflow.update_current_trace(response_preview=content[:500])
        return content


def get_judge(model: str):
    return lambda system, prompt, temperature=0.1: openai_chat(model, system, prompt, temperature)


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith('```'):
        text = text.split('```', 2)[1]
        if text.startswith('json'):
            text = text[4:].strip()

    start = text.find('{')
    end = text.rfind('}')
    if start < 0 or end < start:
        raise ValueError(f'No JSON object found in judge response: {text[:300]}')
    return json.loads(text[start:end + 1])


def bounded_score(value, default: float = 0.0) -> float:
    try:
        return round(max(0.0, min(5.0, float(value))), 2)
    except (TypeError, ValueError):
        return default


def retry_json_call(judge, system: str, prompt: str, fallback: dict) -> dict:
    for attempt in range(3):
        try:
            return extract_json(judge(system, prompt))
        except Exception:
            if attempt == 2:
                return fallback
            time.sleep(0.5)
    return fallback


def load_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    return _embedding_model


def load_category(state: EvaluationState) -> EvaluationState:
    state['category'] = {
        'authoritative_category': str(state['pair']['question_category']).strip(),
    }
    return state


def semantic_node(state: EvaluationState) -> EvaluationState:
    pair = state['pair']
    model = load_embedding_model()

    with mlflow.start_span(name='sentence_embedding_similarity'):
        embeddings = model.encode([pair['human_answers'], pair['ai_answers']], normalize_embeddings=True)
        similarity = max(-1.0, min(1.0, float(np.dot(embeddings[0], embeddings[1]))))

    state['semantic'] = {
        'cosine_similarity': round(similarity, 4),
        'score_0_to_5': round(((similarity + 1.0) / 2.0) * 5.0, 2),
    }
    return state


def claim_extraction_node(judge):
    def node(state: EvaluationState) -> EvaluationState:
        pair = state['pair']
        system = (
            'You extract explicit claims from consumer interview answers. '
            'Do not infer or expand beyond the text. Return only valid JSON.'
        )
        prompt = f"""
Question: {pair['question']}
Category: {state['category']['authoritative_category']}
Human answer: {pair['human_answers']}

Extract only explicit claims:
{{
  "preferences": ["preference"],
  "products_or_brands": ["brand or product"],
  "channels": ["shopping or discovery channel"],
  "constraints": ["size, price, ingredient, package, or lifestyle constraint"],
  "reasons": ["reason given for a preference"],
  "target_context_evidence": ["explicit work, travel, convenience, time-efficiency, or young-professional evidence"],
  "stance": "brief stance summary",
  "tone": "brief tone summary"
}}
"""
        fallback = {
            'preferences': [], 'products_or_brands': [], 'channels': [],
            'constraints': [], 'reasons': [], 'target_context_evidence': [],
            'stance': 'unknown', 'tone': 'unknown',
        }
        with mlflow.start_span(name='claim_extraction', span_type='LLM') as span:
            span.set_inputs({'system': system, 'prompt': prompt})
            state['extraction'] = retry_json_call(judge, system, prompt, fallback)
            span.set_outputs(state['extraction'])
        return state

    return node


def fidelity_judge_node(judge):
    def node(state: EvaluationState) -> EvaluationState:
        pair = state['pair']
        system = (
            'You judge whether the AI preserves the human answer. Score only factual coverage, '
            'stance, specificity, and reasons. Return only valid JSON.'
        )
        prompt = f"""
Question: {pair['question']}
Human claims: {json.dumps(state['extraction'], ensure_ascii=False)}
Human answer: {pair['human_answers']}
AI answer: {pair['ai_answers']}

Return JSON:
{{
  "factual_coverage": 0-5,
  "stance_consistency": 0-5,
  "specificity": 0-5,
  "confidence": 0-5,
  "evidence": ["short exact evidence point"],
  "rationale": "one concise explanation"
}}
"""
        fallback = {
            'factual_coverage': 0, 'stance_consistency': 0, 'specificity': 0,
            'confidence': 0, 'evidence': [],
            'rationale': 'Fidelity judge output could not be parsed.',
            'evaluation_error': True,
        }
        with mlflow.start_span(name='fidelity_judge', span_type='LLM') as span:
            span.set_inputs({'system': system, 'prompt': prompt})
            state['fidelity_judge'] = retry_json_call(judge, system, prompt, fallback)
            span.set_outputs(state['fidelity_judge'])
        return state

    return node


def grounding_judge_node(judge):
    def node(state: EvaluationState) -> EvaluationState:
        pair = state['pair']
        system = (
            'You judge whether AI claims are grounded in the human answer. '
            'Distinguish hallucination from direct contradiction. Return only valid JSON.'
        )
        prompt = f"""
Human answer: {pair['human_answers']}
AI answer: {pair['ai_answers']}

Return JSON:
{{
  "hallucination": 0-5,
  "contradiction": 0-5,
  "unsupported_claims": ["unsupported claim"],
  "contradictory_claims": ["direct contradiction"],
  "confidence": 0-5,
  "rationale": "one concise explanation"
}}

Scoring rules:
- hallucination: 5 means no unsupported additions; 0 means severe invented claims.
- contradiction: 5 means no direct contradiction; 0 means direct contradiction.
"""
        fallback = {
            'hallucination': 0, 'contradiction': 0,
            'unsupported_claims': [], 'contradictory_claims': [],
            'confidence': 0, 'rationale': 'Grounding judge output could not be parsed.',
            'evaluation_error': True,
        }
        with mlflow.start_span(name='grounding_judge', span_type='LLM') as span:
            span.set_inputs({'system': system, 'prompt': prompt})
            state['grounding_judge'] = retry_json_call(judge, system, prompt, fallback)
            span.set_outputs(state['grounding_judge'])
        return state

    return node


def persona_style_judge_node(judge):
    def node(state: EvaluationState) -> EvaluationState:
        pair = state['pair']
        system = (
            'You judge persona and style consistency from the human answer only. '
            'Do not invent target-segment traits. Return only valid JSON.'
        )
        prompt = f"""
Human answer: {pair['human_answers']}
AI answer: {pair['ai_answers']}
Persona profile from all 10 human answers for {pair['person_id']}:
{json.dumps(pair['persona_profile'], ensure_ascii=False)}

Judge the pair against both the current human answer and the recurring persona profile.
Do not infer traits absent from the profile or current answer.

Return JSON:
{{
  "persona_consistency": 0-5,
  "style_consistency": 0-5,
  "observed_persona_traits": ["trait visible in human answer or recurring profile"],
  "confidence": 0-5,
  "rationale": "one concise explanation"
}}
"""
        fallback = {
            'persona_consistency': 0, 'style_consistency': 0,
            'observed_persona_traits': [], 'confidence': 0,
            'rationale': 'Persona/style judge output could not be parsed.',
            'evaluation_error': True,
        }
        with mlflow.start_span(name='persona_style_judge', span_type='LLM') as span:
            span.set_inputs({'system': system, 'prompt': prompt})
            state['persona_style_judge'] = retry_json_call(judge, system, prompt, fallback)
            span.set_outputs(state['persona_style_judge'])
        return state

    return node


def target_context_node(judge):
    def node(state: EvaluationState) -> EvaluationState:
        pair = state['pair']
        system = (
            'You provide a qualitative target-segment lens for young professionals with demanding '
            'schedules and frequent travel. Determine evidence_level and observed work/travel '
            'relevance only from the human answer. Use the AI answer only to check whether that '
            'human evidence is preserved, omitted, or unsupported. Do not infer traits absent from '
            'the human answer. This lens is not part of the numeric fidelity score. Return only valid JSON.'
        )
        prompt = f"""
Human answer (sole source of target-segment evidence): {pair['human_answers']}
AI answer (use only for preservation/omission comparison): {pair['ai_answers']}
Extracted human claims: {json.dumps(state['extraction'], ensure_ascii=False)}

Do not classify a pair as weak or explicit based on AI-added claims.

Return JSON:
{{
  "evidence_level": "none|weak|explicit",
  "observed_work_or_travel_relevance": ["specific observed relevance"],
  "preserved_in_ai": ["target-relevant detail preserved"],
  "missing_or_unsupported": ["missing or unsupported target-relevant detail"],
  "executive_vision_note": "short cautious interpretation for the company's target segment",
  "confidence": 0-5
}}
"""
        fallback = {
            'evidence_level': 'none',
            'observed_work_or_travel_relevance': [],
            'preserved_in_ai': [], 'missing_or_unsupported': [],
            'executive_vision_note': 'No sufficient evidence was found.',
            'confidence': 0,
        }
        with mlflow.start_span(name='target_segment_context', span_type='LLM') as span:
            span.set_inputs({'system': system, 'prompt': prompt})
            state['target_context'] = retry_json_call(judge, system, prompt, fallback)
            span.set_outputs(state['target_context'])
        return state

    return node


def adjudicator_node(judge):
    def node(state: EvaluationState) -> EvaluationState:
        pair = state['pair']
        system = (
            'You adjudicate specialized judge outputs. Resolve conflicts conservatively. '
            'Return only valid JSON.'
        )
        prompt = f"""
Human answer: {pair['human_answers']}
AI answer: {pair['ai_answers']}
Fidelity judge: {json.dumps(state['fidelity_judge'], ensure_ascii=False)}
Grounding judge: {json.dumps(state['grounding_judge'], ensure_ascii=False)}
Persona/style judge: {json.dumps(state['persona_style_judge'], ensure_ascii=False)}

Return the final 0-5 scores:
{{
  "factual_coverage": 0-5,
  "stance_consistency": 0-5,
  "specificity": 0-5,
  "persona_consistency": 0-5,
  "style_consistency": 0-5,
  "hallucination": 0-5,
  "contradiction": 0-5,
  "confidence": 0-5,
  "rationale": "one concise explanation",
  "unsupported_claims": ["claim"],
  "contradictory_claims": ["claim"]
}}
"""
        fallback = {
            'factual_coverage': 0, 'stance_consistency': 0, 'specificity': 0,
            'persona_consistency': 0, 'style_consistency': 0,
            'hallucination': 0, 'contradiction': 0, 'confidence': 0,
            'rationale': 'Adjudicator output could not be parsed.',
            'unsupported_claims': [], 'contradictory_claims': [],
            'evaluation_error': True,
        }
        with mlflow.start_span(name='adjudicator', span_type='LLM') as span:
            span.set_inputs({'system': system, 'prompt': prompt})
            state['primary_judge'] = retry_json_call(judge, system, prompt, fallback)
            span.set_outputs(state['primary_judge'])
        return state

    return node


def aggregate_node(state: EvaluationState) -> EvaluationState:
    pair = state['pair']
    primary = state['primary_judge']

    dimensions = [
        'factual_coverage', 'stance_consistency', 'specificity', 'persona_consistency',
        'style_consistency', 'hallucination', 'contradiction',
    ]
    adjusted = {}

    for dimension in dimensions:
        adjusted[dimension] = bounded_score(primary.get(dimension, 0))

    llm_weights = {
        'factual_coverage': 0.20,
        'stance_consistency': 0.20,
        'specificity': 0.15,
        'persona_consistency': 0.15,
        'style_consistency': 0.10,
        'hallucination': 0.10,
        'contradiction': 0.10,
    }
    llm_score = sum(adjusted[name] * weight for name, weight in llm_weights.items())
    semantic_score = state['semantic']['score_0_to_5']
    overall_5 = (
        0.80 * llm_score
        + 0.20 * semantic_score
    )

    primary_confidence = bounded_score(primary.get('confidence', 0))
    critic_confidence = bounded_score(primary.get('confidence', 0))
    evaluation_error = bool(primary.get('evaluation_error'))

    state['final_score'] = {
        'id': pair['id'],
        'question_category': pair['question_category'],
        'authoritative_category': state['category']['authoritative_category'],
        'question': pair['question'],
        'person_id': pair['person_id'],
        'human_answer': pair['human_answers'],
        'ai_answer': pair['ai_answers'],
        **adjusted,
        'semantic_cosine': state['semantic']['cosine_similarity'],
        'semantic_score': semantic_score,
        'llm_score': round(llm_score, 2),
        'confidence': round((primary_confidence + critic_confidence) / 2, 2),
        'overall_score': round(overall_5 * 20.0, 2),
        'rationale': str(primary.get('rationale', '')),
        'fidelity_judge': state['fidelity_judge'],
        'grounding_judge': state['grounding_judge'],
        'persona_style_judge': state['persona_style_judge'],
        'unsupported_claims': primary.get('unsupported_claims', []),
        'contradictory_claims': primary.get('contradictory_claims', []),
        'target_context': state['target_context'],
        'persona_profile': pair['persona_profile'],
        'persona_profile': pair['persona_profile'],
        'evaluation_error': evaluation_error,
    }
    return state


def build_graph(judge):
    graph = StateGraph(EvaluationState)
    graph.add_node('load_category', load_category)
    graph.add_node('claim_extraction', claim_extraction_node(judge))
    graph.add_node('semantic_check', semantic_node)
    graph.add_node('fidelity_judge', fidelity_judge_node(judge))
    graph.add_node('grounding_judge', grounding_judge_node(judge))
    graph.add_node('persona_style_judge', persona_style_judge_node(judge))
    graph.add_node('target_context', target_context_node(judge))
    graph.add_node('adjudicator', adjudicator_node(judge))
    graph.add_node('aggregate', aggregate_node)

    graph.set_entry_point('load_category')
    graph.add_edge('load_category', 'claim_extraction')
    graph.add_edge('claim_extraction', 'semantic_check')
    graph.add_edge('semantic_check', 'fidelity_judge')
    graph.add_edge('fidelity_judge', 'grounding_judge')
    graph.add_edge('grounding_judge', 'persona_style_judge')
    graph.add_edge('persona_style_judge', 'target_context')
    graph.add_edge('target_context', 'adjudicator')
    graph.add_edge('adjudicator', 'aggregate')
    graph.add_edge('aggregate', END)
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description='Hybrid LangGraph human-simulation evaluation agent')
    parser.add_argument('--model', default='gpt-4.1-mini')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--experiment', default='RB-GenAI-Simulation-Evaluation')
    args = parser.parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    experiment = mlflow.set_experiment(args.experiment)
    mlflow.tracing.enable()
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=experiment.experiment_id))
    pairs = load_pairs(args.limit)
    judge = get_judge(args.model)
    graph = build_graph(judge)
    results = []

    with mlflow.start_run(run_name=f'hybrid_openai_{args.model.replace("/", "_")}'):
        mlflow.set_tags({
            'framework': 'langgraph',
            'judge_type': 'hybrid_llm_embedding',
            'category_source': 'RB_GenAI_Datatest.xlsx question_category',
            'dataset': 'RB_GenAI_Datatest.xlsx',
        })
        persona_profiles = {}
        for pair in pairs:
            persona_profiles.setdefault(pair['person_id'], pair['persona_profile'])
        mlflow.log_dict(persona_profiles, 'persona_profiles.json')

        mlflow.log_params({
            'provider': 'openai',
            'model': args.model,
            'n_pairs': len(pairs),
            'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
        })

        mlflow.log_text(json.dumps([{
            'id': pair['id'],
            'question': pair['question'],
            'person_id': pair['person_id'],
            'human_answer': pair['human_answers'],
            'ai_answer': pair['ai_answers'],
        } for pair in pairs], indent=2), 'evaluation_inputs.json')

        for index, pair in enumerate(pairs, start=1):
            print(f'Evaluating pair {index}/{len(pairs)}: id={pair["id"]}', flush=True)
            with mlflow.start_span(
                name=f'evaluate_pair_{pair["id"]}',
                span_type='CHAIN',
            ) as pair_span:
                pair_span.set_inputs({
                    'pair_id': pair['id'],
                    'person_id': pair['person_id'],
                    'question': pair['question'],
                    'human_answer': pair['human_answers'],
                    'ai_answer': pair['ai_answers'],
                })
                mlflow.update_current_trace(
                    request_preview=f"Pair {pair['id']} | {pair['question']} | Human: {pair['human_answers'][:300]}",
                    tags={'pair_id': str(pair['id']), 'person_id': pair['person_id']},
                )
                output = graph.invoke({'pair': pair})
                result = output['final_score']
                pair_span.set_outputs(result)
                mlflow.update_current_trace(
                    response_preview=f"Overall score: {result['overall_score']} | Rationale: {result['rationale'][:300]}",
                )
            results.append(result)

            valid_results = [r for r in results if not r['evaluation_error']]
            mlflow.log_metric('running_overall_mean', reporting.mean([r['overall_score'] for r in valid_results]), step=index)
            mlflow.log_metric('running_confidence_mean', reporting.mean([r['confidence'] for r in valid_results]), step=index)
            mlflow.log_dict(result, f'pair_results/pair_{pair["id"]}.json')
            mlflow.log_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                f'evaluation_logs/pair_{pair["id"]}.json',
            )

        summary = reporting.summarize(results)
        csv_path, summary_path = reporting.write_results(results, summary)
        executive_summary = reporting.summarize_with_llm(judge, results, summary)
        dashboard.generate(results, summary)

        executive_path = reporting.OUTPUT_DIR / 'executive_summary.json'
        executive_path.write_text(json.dumps(executive_summary, indent=2), encoding='utf-8')

        for name, value in summary.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(name, value)

        mlflow.log_artifact(str(csv_path))
        mlflow.log_artifact(str(summary_path))
        mlflow.log_artifact(str(executive_path))
        mlflow.log_text(json.dumps(summary, indent=2), 'logs/summary.json')
        mlflow.flush_trace_async_logging()

    print(json.dumps(summary, indent=2))
    print(json.dumps(executive_summary, indent=2))


if __name__ == '__main__':
    main()
