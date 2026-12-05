# RB GenAI Human-Simulation Evaluation

This project evaluates paired human and AI answers using a modular Python pipeline. It combines four semantic metrics (cosine similarity, BERTScore, BLEURT, and MoverScore), an LLM-as-a-Judge, claim-level consistency analysis, deterministic aggregation, and MLflow tracking. BLEU and ROUGE-L are retained as diagnostics and do not contribute to the final score.

## How the Solution Works

### Business Solution

The system compares real answers with AI-simulated answers and shows how closely the simulation preserves individual preferences, behavior, and communication style.

```mermaid
flowchart LR
    A[Human and AI answers] --> B[Measure fidelity]
    B --> C[Find strengths and gaps]
    C --> D[Review results by person and category]
    D --> E[Dashboard and recommended actions]
```

### Technical Flow

The technical workflow is implemented in modular Python files under `src/`. LangGraph is optional; the current 30-pair pipeline uses deterministic orchestration for clear reproducibility.

```mermaid
flowchart TD
    A[Excel answer pairs] --> B[Data validation and preprocessing]

    B --> C1[Cosine similarity]
    B --> C2[BERTScore F1]
    B --> C3[BLEURT]
    B --> C4[MoverScore]
    B --> C5[BLEU / ROUGE-L diagnostics]
    B --> D[LLM-as-a-Judge]

    C1 --> S[Semantic fidelity<br/>Equal average of 4 metrics]
    C2 --> S
    C3 --> S
    C4 --> S

    D --> D1[Behaviour alignment]
    D --> D2[Preference alignment]
    D --> D3[Personality alignment]
    D --> D4[Context alignment]
    D --> D5[Expressive alignment<br/>Reported separately]
    D --> F[Factual consistency<br/>Contradiction and unsupported-claim penalties]

    D1 --> H[Behavioural fidelity<br/>Average of 4 judge dimensions]
    D2 --> H
    D3 --> H
    D4 --> H

    S --> A1[Final score<br/>30% semantic + 50% behavioural + 20% factual]
    H --> A1
    F --> A1

    A1 --> R[JSON / CSV results]
    R --> V[Dashboard]
    R --> P[Technical PDF]
    R --> Q[CEO PowerPoint]
    R --> M[MLflow tracking]
```

## Components

### Modular source files

- `src/data_loader.py`: workbook loading, validation, and data-quality reporting.
- `src/preprocessing.py`: text cleaning and normalized pair data.
- `src/semantic_evaluation.py`: cosine similarity, BERTScore, BLEURT, MoverScore, and BLEU/ROUGE-L diagnostics.
- `src/llm_judge.py`: configurable OpenAI judge with caching.
- `src/claim_analysis.py`: contradiction and unsupported-claim rates.
- `src/scoring.py`: 0–100 component normalization and provisional weights.
- `src/aggregation.py`: pair, person, category, and overall aggregation.
- `src/pipeline.py`: end-to-end orchestration and MLflow logging.

### `reporting.py`

Produces evaluation summaries and machine-readable outputs:

- `deliverables/llm_judge_results.csv`
- `deliverables/llm_judge_summary.json`
- `deliverables/executive_summary.json`
- Person and category aggregates
- LLM-generated executive findings
- Target-context findings kept separate from numerical fidelity

### `dashboard.py`

Produces visual outputs:

- `deliverables/dashboard.html`
- Six-dimension radar chart
- Participant bar chart
- 30-question heatmap
- Target-context evidence count and person-level view
- `deliverables/dashboard/person_target_context.png`: person-level target-context chart
- Lowest-scoring distortion examples

### MLflow

The modular evaluation run stores:

- Provider and model parameters
- Aggregate metrics
- Pair-level JSON records and CSV/JSON artifacts

The separate LangGraph workflow in `graph.py` emits pair-level trace spans for inputs, outputs, judge calls, and timing. It uses a different evaluation design; those traces are not the source of the modular pipeline's reported scores. The local tracking database is `mlflow.db`.

## Setup

Create or activate the virtual environment:

```bash
cd /path/to/ai-evaluation-agent
source .venv/bin/activate
pip install -r requirements.txt
```

Set the OpenAI key in `.env`:

```env
OPENAI_API_KEY=your-key-here
```

Do not commit `.env`. It is excluded by `.gitignore`.

## Run the Evaluation

Use five pairs for a cost-controlled test:

```bash
.venv/bin/python pipeline.py --data data/RB_GenAI_Datatest.xlsx --output outputs --limit 5
```

Use all 30 pairs:

```bash
.venv/bin/python pipeline.py --data data/RB_GenAI_Datatest.xlsx --output outputs
```

## Open MLflow

Start the UI on port 5001:

```bash
.venv/bin/mlflow ui \
  --backend-store-uri sqlite:///mlflow.db \
  --host 127.0.0.1 \
  --port 5001
```

Open:

```text
http://127.0.0.1:5001
```

Select `RB-GenAI-Simulation-Evaluation` and open:

- **Overview** for experiment metadata
- **Evaluation runs** for metrics and artifacts
- **Traces** for span inputs and outputs
- **Artifacts** for CSV, JSON, and dashboard files

## Scoring

The provisional 0–100 overall score combines:

- 30% semantic fidelity
- 50% behavioural and individual fidelity
- 20% factual consistency

Semantic fidelity is the equally weighted average of cosine similarity, BERTScore, BLEURT-20-D6, and MoverScore. BLEU and ROUGE-L remain available as diagnostic metrics but do not affect the final score. BLEURT-20-D6 is downloaded on first run to `~/.cache/bleurt/BLEURT-20-D6` (approximately 171 MB); MoverScore downloads its MNLI-BERT checkpoint on first import. The LLM judge's behavioural, preference, personality, and contextual scores are averaged into behavioural fidelity; expressive alignment is reported separately. Its contradiction and unsupported-claim findings feed into factual consistency, with contradictions penalized more heavily.

The final score is `0.30 × semantic_fidelity + 0.50 × behavioural_fidelity + 0.20 × factual_consistency`. These starting weights and metric transformations are not empirically calibrated; validate them against human ratings before using scores for high-stakes decisions.

The target-context lens is qualitative and is not included in the numeric score.

The LLM judge scores each dimension from 0–4:

- Behavioural alignment
- Preference alignment
- Personality alignment
- Contextual alignment
- Expressive alignment (reported separately)

An evaluation error is flagged instead of silently producing a trustworthy zero score.

## Final Deliverables

- `outputs/evaluation_results.csv`: Pair-level results
- `outputs/evaluation_results.json`: Complete JSON results
- `deliverables/dashboard.html`: Interactive HTML dashboard
- `outputs/technical_report.pdf`: Technical report (regenerate with `python create_technical_report.py`)
- `outputs/CEO_presentation.pptx`: Three-slide CEO presentation
- MLflow run: Metrics, artifacts, and trace spans

## Limitations

- The 30-pair dataset is exploratory, not statistically representative.
- Categories come from the workbook's `question_category` field and are not inferred during evaluation.
- Persona profiles cover only C, G, and S in this 30-pair subset, using each person's 10 available human answers. They are not profiles of all humans in a larger population.
- Local embeddings are semantic similarity signals, not factual verification.
- Full confidence requires human-calibrated labels and multiple judge runs.
# ai-evaluation-agent
