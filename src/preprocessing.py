from __future__ import annotations

import re
import pandas as pd


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result['human_answer_clean'] = result['human_answer'].map(clean_text)
    result['ai_answer_clean'] = result['ai_answer'].map(clean_text)
    return result
