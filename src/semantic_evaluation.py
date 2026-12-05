from __future__ import annotations

from dataclasses import dataclass
from collections import Counter, defaultdict
from math import log
from pathlib import Path
import shutil
import urllib.request
import zipfile

import nltk
import numpy as np
import pandas as pd
from bert_score import score as bert_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer


BLEURT_CHECKPOINT_URL = 'https://storage.googleapis.com/bleurt-oss-21/BLEURT-20-D6.zip'


def _ensure_bleurt_checkpoint(checkpoint: str | Path) -> Path:
    checkpoint_path = Path(checkpoint).expanduser()
    if (checkpoint_path / 'bleurt_config.json').is_file():
        return checkpoint_path

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path = checkpoint_path.parent / f'{checkpoint_path.name}.zip'
    temporary_path = checkpoint_path.parent / f'{checkpoint_path.name}.download'
    try:
        print(f'Downloading BLEURT checkpoint to {checkpoint_path}')
        with urllib.request.urlopen(BLEURT_CHECKPOINT_URL, timeout=60) as response:
            with temporary_path.open('wb') as archive_file:
                shutil.copyfileobj(response, archive_file)
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path.replace(archive_path)

        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                member_path = Path(member.filename)
                if member_path.is_absolute() or '..' in member_path.parts:
                    raise ValueError(f'Unsafe path in BLEURT checkpoint archive: {member.filename}')
            archive.extractall(checkpoint_path.parent)
    finally:
        temporary_path.unlink(missing_ok=True)
        archive_path.unlink(missing_ok=True)

    if not (checkpoint_path / 'bleurt_config.json').is_file():
        raise FileNotFoundError(f'BLEURT checkpoint was not found after extraction: {checkpoint_path}')
    return checkpoint_path


def _get_moverscore_idf_dict(sentences: list[str], moverscore) -> defaultdict:
    counts = Counter()
    for sentence in sentences:
        counts.update(moverscore.process(sentence))

    document_count = len(sentences)
    idf = defaultdict(lambda: log((document_count + 1) / 1))
    idf.update({
        token_id: log((document_count + 1) / (count + 1))
        for token_id, count in counts.items()
    })
    return idf


@dataclass
class SemanticEvaluator:
    embedding_model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'
    bert_model_name: str = 'distilbert-base-uncased'
    bleurt_checkpoint: str | Path = '~/.cache/bleurt/BLEURT-20-D6'

    def __post_init__(self):
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        from bleurt.score import BleurtScorer

        checkpoint = _ensure_bleurt_checkpoint(self.bleurt_checkpoint)
        self.bleurt_scorer = BleurtScorer(str(checkpoint))
        try:
            nltk.download('punkt', quiet=True)
        except Exception:
            pass

    @staticmethod
    def _normalize(value: float) -> float:
        return round(max(0.0, min(100.0, 100.0 * float(value))), 2)

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        humans = df['human_answer_clean'].tolist()
        ais = df['ai_answer_clean'].tolist()

        embeddings_human = self.embedding_model.encode(humans, normalize_embeddings=True)
        embeddings_ai = self.embedding_model.encode(ais, normalize_embeddings=True)
        cosine_scores = np.sum(embeddings_human * embeddings_ai, axis=1)

        precision, recall, f1 = bert_score(
            ais,
            humans,
            model_type=self.bert_model_name,
            lang='en',
            rescale_with_baseline=False,
            verbose=False,
        )

        bleurt_scores = self.bleurt_scorer.score(references=humans, candidates=ais)

        import moverscore

        ref_idf = _get_moverscore_idf_dict(humans, moverscore)
        hyp_idf = _get_moverscore_idf_dict(ais, moverscore)
        moverscore_scores = moverscore.word_mover_score(
            humans,
            ais,
            ref_idf,
            hyp_idf,
            n_gram=1,
            batch_size=256,
        )

        rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        smoothing = SmoothingFunction().method1

        rows = []
        for i, row in enumerate(df.to_dict('records')):
            human_tokens = nltk.word_tokenize(row['human_answer_clean'].lower())
            ai_tokens = nltk.word_tokenize(row['ai_answer_clean'].lower())
            bleu = sentence_bleu([human_tokens], ai_tokens, smoothing_function=smoothing)
            rouge_result = rouge.score(row['human_answer_clean'], row['ai_answer_clean'])

            rows.append({
                **row,
                'cosine_similarity_raw': round(float(cosine_scores[i]), 6),
                'cosine_similarity_100': self._normalize((float(cosine_scores[i]) + 1.0) / 2.0),
                'bertscore_precision': round(float(precision[i].item()) * 100.0, 2),
                'bertscore_recall': round(float(recall[i].item()) * 100.0, 2),
                'bertscore_f1': round(float(f1[i].item()) * 100.0, 2),
                'bleu': round(float(bleu) * 100.0, 2),
                'rouge1_f1': round(float(rouge_result['rouge1'].fmeasure) * 100.0, 2),
                'rouge2_f1': round(float(rouge_result['rouge2'].fmeasure) * 100.0, 2),
                'rougeL_f1': round(float(rouge_result['rougeL'].fmeasure) * 100.0, 2),
                'bleurt_status': 'available',
                'bleurt_score': round(float(bleurt_scores[i]), 6),
                'bleurt_score_100': self._normalize(float(bleurt_scores[i])),
                'moverscore_status': 'available',
                'moverscore_score': round(float(moverscore_scores[i]), 6),
                'moverscore_score_100': self._normalize(float(moverscore_scores[i])),
            })
        return pd.DataFrame(rows)
