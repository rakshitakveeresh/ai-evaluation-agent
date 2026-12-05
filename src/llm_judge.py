from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable


class OpenAIJudge:
    def __init__(self, model: str = 'gpt-4.1-mini', temperature: float = 0.1, cache_dir: str | Path | None = None):
        self.model = model
        self.temperature = temperature
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, payload: dict) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode('utf-8')).hexdigest()

    def _chat(self, system: str, prompt: str) -> str:
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise RuntimeError('OPENAI_API_KEY is not configured')
        body = json.dumps({
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': prompt},
            ],
            'temperature': self.temperature,
            'response_format': {'type': 'json_object'},
        }).encode('utf-8')
        request = urllib.request.Request(
            'https://api.openai.com/v1/chat/completions',
            data=body,
            headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.loads(response.read().decode('utf-8'))
        return payload['choices'][0]['message']['content']

    def judge_pair(self, row: dict) -> dict:
        system = (
            'You evaluate whether an AI response accurately simulates a real human. '
            'Use only the supplied human answer as reference evidence. '
            'Do not reward verbosity or marketing language. '
            'If AI information is absent from the human answer, label it unsupported by available evidence, not necessarily false. '
            'Return only valid JSON.'
        )
        prompt = f"""
Question category: {row['question_category']}
Question: {row['question']}
Person ID: {row['person_id']}

Human answer:
{row['human_answer_clean']}

AI answer:
{row['ai_answer_clean']}

Return JSON with exactly these fields:
{{
  "semantic_alignment": 0,
  "behavioural_alignment": 0,
  "preference_alignment": 0,
  "personality_alignment": 0,
  "contextual_alignment": 0,
  "expressive_alignment": 0,
  "contradictions": ["specific contradiction with human evidence"],
  "unsupported_claims": ["claim absent from human answer"],
  "lost_nuances": ["meaningful omitted or oversimplified detail"],
  "explanation": "concise evidence-based explanation"
}}

Scoring: 0 completely misaligned, 1 poor, 2 partial, 3 strong, 4 very strong.
Cite specific evidence from both answers in the explanation and lists.
Distinguish contradiction from unsupported evidence.
"""
        cache_payload = {'model': self.model, 'temperature': self.temperature, 'system': system, 'prompt': prompt}
        cache_path = None
        if self.cache_dir:
            cache_path = self.cache_dir / f"{self._cache_key(cache_payload)}.json"
            if cache_path.exists():
                return json.loads(cache_path.read_text(encoding='utf-8'))

        for attempt in range(3):
            try:
                text = self._chat(system, prompt)
                text = text.strip()
                start = text.find('{')
                end = text.rfind('}')
                if start < 0 or end < start:
                    raise ValueError('No JSON object found')
                result = json.loads(text[start:end + 1])
                if cache_path:
                    cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
                return result
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5)

    def judge_rows(self, df):
        results = []
        status = 'available'
        for _, row in df.iterrows():
            try:
                results.append(self.judge_pair(row.to_dict()))
            except (RuntimeError, urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError) as error:
                status = 'unavailable'
                results.append({
                    'status': 'unavailable',
                    'error': str(error),
                    'semantic_alignment': None,
                    'behavioural_alignment': None,
                    'preference_alignment': None,
                    'personality_alignment': None,
                    'contextual_alignment': None,
                    'expressive_alignment': None,
                    'contradictions': [],
                    'unsupported_claims': [],
                    'lost_nuances': [],
                    'explanation': 'LLM judge unavailable.',
                })
        return results, status
