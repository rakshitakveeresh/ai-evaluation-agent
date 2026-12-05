from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import mlflow

from .data_loader import dataset_report, load_and_validate
from .preprocessing import preprocess
from .semantic_evaluation import SemanticEvaluator
from .llm_judge import OpenAIJudge
from .claim_analysis import calculate_claim_rates, extract_claims_human_reference
from .scoring import calculate_pair_score
from .aggregation import aggregate


class EvaluationPipeline:
    def __init__(self, data_path: str, output_dir: str, config: dict):
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config

    def run(self, limit: int | None = None) -> dict:
        df = load_and_validate(self.data_path)
        validation = dataset_report(df)
        df = preprocess(df)
        if limit:
            df = df.head(limit).copy()

        semantic_evaluator = SemanticEvaluator(
            embedding_model_name=self.config['models']['sentence_transformer'],
            bert_model_name=self.config['models']['bertscore_model'],
            bleurt_checkpoint=self.config['models']['bleurt_checkpoint'],
        )
        judge = OpenAIJudge(
            model=self.config['llm']['model'],
            temperature=self.config['llm']['temperature'],
            cache_dir=self.output_dir / 'cache' / 'llm',
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            semantic_future = executor.submit(semantic_evaluator.evaluate, df)
            llm_future = executor.submit(judge.judge_rows, df)
            semantic_df = semantic_future.result()
            llm_results, llm_status = llm_future.result()

        pair_results = []
        for index, row in enumerate(semantic_df.to_dict('records')):
            llm_result = llm_results[index]
            ai_claim_count = max(1, len(extract_claims_human_reference(row['ai_answer_clean'])))
            claim_metrics = calculate_claim_rates(llm_result, ai_claim_count)

            result = {
                **row,
                'llm_judge_status': llm_status if llm_result.get('status') != 'unavailable' else 'unavailable',
                'llm_judge': llm_result,
                'claim_analysis': claim_metrics,
            }

            scoring = calculate_pair_score(
                semantic_metrics={
                    'cosine_similarity_100': row['cosine_similarity_100'],
                    'bertscore_f1': row['bertscore_f1'],
                    'bleu': row['bleu'],
                    'rougeL_f1': row['rougeL_f1'],
                    'bleurt_score_100': row['bleurt_score_100'],
                    'moverscore_score_100': row['moverscore_score_100'],
                },
                llm_judge=llm_result,
                claim_metrics={
                    'contradiction_count': claim_metrics['contradiction_count'],
                    'unsupported_claim_count': claim_metrics['unsupported_claim_count'],
                    'lost_nuance_count': claim_metrics['lost_nuance_count'],
                    'ai_claim_denominator': ai_claim_count,
                    'contradiction_rate': claim_metrics['contradiction_rate'],
                    'unsupported_claim_rate': claim_metrics['unsupported_claim_rate'],
                    'contradiction_penalty': self.config['scoring']['contradiction_penalty'],
                    'unsupported_claim_penalty': self.config['scoring']['unsupported_claim_penalty'],
                },
                weights={
                    'semantic_fidelity': self.config['scoring']['semantic_fidelity_weight'],
                    'behavioural_individual_fidelity': self.config['scoring']['behavioural_fidelity_weight'],
                    'factual_consistency': self.config['scoring']['factual_consistency_weight'],
                },
                semantic_metric_weights=self.config['evaluation']['semantic_metric_weights'],
            )
            result.update(scoring)
            result['ai_claim_denominator'] = ai_claim_count
            pair_results.append(result)

        result_df = pd.DataFrame(pair_results)
        aggregate_summary = aggregate(result_df)

        mlflow.set_tracking_uri(f"sqlite:///{self.output_dir.parent / 'mlflow.db'}")
        mlflow.set_experiment('RB-GenAI-Simulation-Evaluation')

        output = {
            'metadata': {
                'dataset': str(self.data_path),
                'validation': validation,
                'llm_status': llm_status,
                'llm_model': self.config['llm']['model'],
                'weights': self.config['scoring'],
                'semantic_metric_weights': self.config['evaluation']['semantic_metric_weights'],
                'note': 'Semantic fidelity averages cosine similarity, BERTScore, BLEURT, and MoverScore. BLEU and ROUGE are reported as diagnostics only.',
            },
            'summary': aggregate_summary,
            'pairs': pair_results,
        }

        (self.output_dir / 'evaluation_results.json').write_text(
            json.dumps(output, indent=2, ensure_ascii=False, default=str),
            encoding='utf-8',
        )
        result_df.to_csv(self.output_dir / 'evaluation_results.csv', index=False)

        with mlflow.start_run(run_name='modular_five_evaluator'):
            mlflow.set_tags({
                'framework': 'modular-python',
                'llm_status': llm_status,
                'dataset': 'RB_GenAI_Datatest.xlsx',
            })
            mlflow.log_params({
                'n_pairs': len(df),
                'llm_model': self.config['llm']['model'],
                'sentence_transformer': self.config['models']['sentence_transformer'],
                'bertscore_model': self.config['models']['bertscore_model'],
            })
            for name, value in aggregate_summary.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(name, value)
            mlflow.log_artifact(str(self.output_dir / 'evaluation_results.json'))
            mlflow.log_artifact(str(self.output_dir / 'evaluation_results.csv'))

        return output
