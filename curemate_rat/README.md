# CureMate RAT — Retrieval-Augmented Thinking Engine

> **Standalone, production-grade, provider-agnostic** iterative reasoning for clinical AI.

## Architecture

```
┌─────────┐    ┌──────────┐    ┌──────────┐
│  THINK  │───▶│ RETRIEVE │───▶│  REVISE  │──┐
└─────────┘    └──────────┘    └──────────┘  │
     ▲                                        │
     └────────────────────────────────────────┘
               (repeat until confident)
                        │
                        ▼
                 ┌────────────┐
                 │   ASSESS   │
                 └────────────┘
```

Each **think** step produces a structured `ThinkStep` (partial reasoning + knowledge gaps + retrieval query + confidence score). Evidence from the **retrieve** step is accumulated and fed back. Once confidence ≥ threshold (or max iterations reached), a `FinalAssessment` is produced.

## Package Layout

```
curemate_rat/
├── __init__.py            # Public API
├── config.py              # RATConfig (Pydantic)
├── models.py              # ThinkStep, FinalAssessment, RATResult
├── engine.py              # Core iterative loop
├── exceptions.py          # Exception hierarchy
├── _logging.py            # Structured logging with correlation IDs
├── providers/
│   ├── base.py            # BaseLLMProvider ABC
│   ├── deepseek.py        # DeepSeek R1 / OpenAI-compatible
│   └── mock.py            # Deterministic mock (zero-latency, no API key)
├── retrievers/
│   ├── base.py            # BaseRetriever ABC
│   └── callback.py        # Wrap any async function
├── adapters/
│   └── medcure.py         # Bridge to medical_ai_agent LangGraph
└── tests/
    ├── conftest.py
    ├── test_engine.py
    ├── test_models.py
    └── test_providers.py
```

## Quick Start

```python
from curemate_rat import RATEngine, RATConfig
from curemate_rat.retrievers import CallbackRetriever

# 1. Configure
config = RATConfig.from_env()  # reads DEEPSEEK_API_KEY, RAT_MAX_ITERATIONS, etc.

# 2. Plug in your retriever (any async search function)
async def my_search(query: str) -> list[str]:
    docs = await my_vectorstore.search(query)
    return [d.page_content for d in docs]

retriever = CallbackRetriever(my_search)

# 3. Run
engine = RATEngine(config, retriever=retriever)
result = await engine.run("Patient is 55 M with T2DM and HTN …")

print(result.assessment.assessment_summary)
print(f"Completed in {result.total_iterations} iterations, {result.duration_seconds:.1f}s")
```

## Integration with MedCure Agent

The adapter does **zero modifications** to the existing `medical_ai_agent` codebase:

```python
from curemate_rat.adapters.medcure import MedcureRATAdapter

adapter = MedcureRATAdapter()

# Option A: call directly with state dict
state_update = await adapter.run(current_state)

# Option B: use as a LangGraph node
workflow.add_node("reasoning", adapter.as_node())
```

## Configuration

| Env Variable                | Default                         | Description                       |
|-----------------------------|---------------------------------|-----------------------------------|
| `DEEPSEEK_API_KEY`          | *(empty → mock provider)*       | API key for DeepSeek R1           |
| `RAT_MAX_ITERATIONS`        | `3`                             | Max think-retrieve cycles         |
| `RAT_CONFIDENCE_THRESHOLD`  | `0.80`                          | Stop when confidence ≥ this       |
| `DEEPSEEK_BASE_URL`         | `https://api.deepseek.com/v1`   | OpenAI-compatible endpoint        |
| `DEEPSEEK_MODEL`            | `deepseek-reasoner`             | Model identifier                  |

## Testing

```bash
pip install -e ".[dev]"
pytest curemate_rat/tests/ -v
```

All tests use the mock provider — **no API key required**.

## Design Principles

- **Zero coupling** — the core engine knows nothing about LangGraph, medical models, or databases
- **Dependency injection** — providers and retrievers are pluggable interfaces
- **Graceful degradation** — every failure has a safe fallback (mock provider, empty retrieval, conservative assessment)
- **Structured logging** — correlation IDs tie every log line to a session
- **Immutable models** — all data objects are Pydantic v2 `BaseModel`s
