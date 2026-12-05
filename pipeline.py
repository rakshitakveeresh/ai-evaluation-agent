from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.pipeline import EvaluationPipeline


ROOT = Path(__file__).resolve().parent


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='Human-simulation fidelity evaluation pipeline')
    parser.add_argument('--data', default='RB_GenAI_Datatest.xlsx')
    parser.add_argument('--config', default='config/config.yaml')
    parser.add_argument('--output', default='outputs')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    load_dotenv(ROOT / '.env')
    config = load_config(args.config)
    pipeline = EvaluationPipeline(args.data, args.output, config)
    result = pipeline.run(limit=args.limit)
    print(json.dumps(result['summary'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
