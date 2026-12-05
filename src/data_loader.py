from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_and_validate(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_excel(path, sheet_name='answer_pairs')
    required = {
        'id', 'question_category', 'question', 'person_id',
        'human_answers', 'ai_answers',
    }
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f'Missing required columns: {sorted(missing_columns)}')

    report = {
        'row_count': len(df),
        'missing_values': df[list(required)].isna().sum().to_dict(),
        'duplicate_rows': int(df.duplicated().sum()),
        'person_counts': df['person_id'].value_counts().to_dict(),
        'category_counts': df['question_category'].value_counts().to_dict(),
    }

    if df[list(required)].isna().any().any():
        raise ValueError(f'Dataset has missing values: {report["missing_values"]}')
    if report['duplicate_rows']:
        raise ValueError(f'Dataset has duplicate rows: {report["duplicate_rows"]}')

    df = df.rename(columns={'human_answers': 'human_answer', 'ai_answers': 'ai_answer'})
    df['person_id'] = df['person_id'].astype(str)
    df['question_category'] = df['question_category'].astype(str)
    df['human_answer'] = df['human_answer'].astype(str)
    df['ai_answer'] = df['ai_answer'].astype(str)
    return df


def dataset_report(df: pd.DataFrame) -> dict:
    return {
        'row_count': len(df),
        'missing_values': df.isna().sum().to_dict(),
        'duplicate_rows': int(df.duplicated().sum()),
        'person_counts': df['person_id'].value_counts().to_dict(),
        'category_counts': df['question_category'].value_counts().to_dict(),
    }
