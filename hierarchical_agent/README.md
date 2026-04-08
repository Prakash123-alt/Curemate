# CureMate AI - Hierarchical Medical Agent

A sophisticated AI-powered medical assistant that combines hybrid search, deep reasoning, and proactive monitoring to provide accurate medical information.

## Features

- **Hybrid Medical Search**: Multi-source verification using DuckDuckGo, FDA, PubMed, and RxNav APIs
- **Deep Reasoning**: SOCRATES/OPQRST clinical interviews and SBAR diagnosis
- **Proactive Monitoring**: Automatic follow-up scheduling for high-risk cases
- **Memory System**: Vertex AI-powered patient profile management
- **Trust Scoring**: Verified medical information with confidence ratings

## Architecture

```
User Query → Risk Router → Planner → Hybrid Search → Synthesizer 
    → Quality Monitor → [Deep Reasoning] → Proactive Monitor → Memory → Response
```

## Installation

### Prerequisites

- Python 3.10+
- Google API Key (Gemini)
- Vertex AI credentials (optional, for memory features)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd medcure_GDGE
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   
   Create a `.env` file in the project root:
   
   ```env
   # Required: Google API Key (for Gemini LLM)
   GOOGLE_API_KEY=your_google_api_key_here
   
   # Optional: Google Custom Search (enhances web search)
   GOOGLE_SEARCH_API_KEY=your_google_search_api_key
   GOOGLE_SEARCH_CX=your_google_search_cx
   
   # Optional: DrugBank API (for drug interactions)
   DRUGBANK_API_KEY=your_drugbank_api_key
   
   # Optional: Vertex AI (for memory features)
   GOOGLE_PROJECT_ID=your_project_id
   GOOGLE_LOCATION=your_location
   ```

## Configuration

### Free APIs (No Setup Required)

The following APIs are **free** and work immediately:

| API | Purpose | Status |
|-----|---------|--------|
| **DuckDuckGo** | Web search | ✅ Active |
| **FDA** | Adverse events, recalls | ✅ Active |
| **PubMed** | Clinical literature | ✅ Active |
| **RxNav (NIH)** | Drug information | ✅ Active |

### Optional APIs

#### Google Custom Search (Optional)

To enhance web search results:

1. Go to [Google Cloud Console](https://console.cloud.google.com)
2. Create a project or select existing
3. Enable [Custom Search API](https://console.cloud.google.com/apis/library/customsearch.googleapis.com)
4. Create API credentials
5. Set up a Custom Search Engine at [Google Programmable Search](https://programmablesearch.google.com)
6. Add to `.env`:
   ```env
   GOOGLE_SEARCH_API_KEY=your_api_key
   GOOGLE_SEARCH_CX=your_search_engine_id
   ```

#### DrugBank API (Optional)

For enhanced drug interaction data:

1. Register at [DrugBank](https://go.drugbank.com/)
2. Get API key
3. Add to `.env`:
   ```env
   DRUGBANK_API_KEY=your_drugbank_api_key
   ```

## Usage

### Command Line Interface

```bash
python -m hierarchical_agent.main
```

### Python API

```python
from hierarchical_agent.graph import get_graph_builder

# Get the graph
graph_builder = get_graph_builder()
app = graph_builder.compile()

# Run a query
initial_state = {
    "query": "What are the side effects of aspirin?",
    "user_id": "user_123",
    "lane": "fast_track"
}

config = {
    "configurable": {
        "thread_id": "session_001"
    }
}

result = await app.ainvoke(initial_state, config=config)
print(result["final_response"])
```

### Hybrid Search Only

```python
from hierarchical_agent.hybrid_medical_search import HybridMedicalSearch

search = HybridMedicalSearch()
results = await search.search("metformin side effects", "drug_interaction")

for result in results:
    print(f"[{result.source}] {result.title}")
    print(f"Verified: {result.verified}")
    print(f"Trust Score: {result.relevance_score:.2f}")
```

## Testing

### Run All Tests

```bash
python -m hierarchical_agent.test.test_comprehensive
```

### Run Specific Tests

```bash
# Hybrid search tests
python -m hierarchical_agent.test.test_hybrid_search

# Full agent flow
python test_full_agent.py

# Deep reasoning
python test_deep_reasoning.py

# Proactive monitoring
python test_proactive_monitor.py
```

## API Details

### DuckDuckGo (Free)
- **Purpose**: Web search fallback
- **Rate Limit**: Unlimited
- **Setup**: No configuration needed

### FDA API (Free)
- **Purpose**: Adverse events, recalls, drug shortages
- **Rate Limit**: 1000 requests/hour
- **Setup**: No configuration needed

### PubMed API (Free)
- **Purpose**: Clinical literature, peer-reviewed studies
- **Rate Limit**: 3 requests/second
- **Setup**: No configuration needed

### RxNav API (Free)
- **Purpose**: Drug identification, interactions (NIH)
- **Rate Limit**: 40 requests/second
- **Setup**: No configuration needed

### Google Custom Search (Optional)
- **Purpose**: Enhanced web search
- **Rate Limit**: 100 queries/day (free tier)
- **Setup**: Requires API key + CX

### DrugBank (Optional)
- **Purpose**: Enhanced drug interactions
- **Rate Limit**: 5000 requests/day
- **Setup**: Requires API key

## Trust Scoring

Results are ranked by trust score:

| Source | Base Score | Verified |
|--------|------------|----------|
| FDA | 1.0 | ✅ |
| PubMed | 0.95 | ✅ |
| RxNav | 0.95 | ✅ |
| DrugBank | 0.95 | ✅ |
| DuckDuckGo | 0.7-0.8 | ❌ |
| Google Search | 0.7 | ❌ |

## Deep Reasoning

### SOCRATES Framework

- **S**ite - Location of symptom
- **O**nset - When it started
- **C**haracter - Type of pain/sensation
- **R**adiation - Does it spread?
- **A**ssociated symptoms
- **T**iming - Duration
- **E**xacerbating factors
- **S**everity - Scale 1-10

### SBAR Diagnosis

- **S**ituation - Patient status
- **B**ackground - Relevant history
- **A**ssessment - Clinical findings
- **R**ecommendation - Action plan

## Proactive Monitoring

Automatic follow-up scheduling based on risk level:

| Risk Level | Follow-up Time |
|------------|---------------|
| RED Alert | 4 hours |
| AMBER Alert | 12 hours |
| Pain Symptoms | 8 hours |
| Drug Interactions | 24 hours |
| Low Risk | No follow-up |

## Troubleshooting

### DuckDuckGo Not Working

```bash
pip install ddgs
```

### Google Search 403 Error

Enable Custom Search API:
https://console.cloud.google.com/apis/library/customsearch.googleapis.com

### Memory Features Not Working

Ensure Vertex AI credentials are set:
```env
GOOGLE_PROJECT_ID=your_project_id
GOOGLE_LOCATION=your_location
```

## Project Structure

```
hierarchical_agent/
├── graph.py              # Main LangGraph workflow
├── state.py              # AgentState TypedDict
├── config.py             # API configuration
├── risk_router.py        # Fast track / Safety check
├── planner.py            # Query classification
├── hybrid_medical_search.py  # Hybrid search engine
├── synthesizer_fast.py   # Quick synthesis
├── synthesizer.py        # Deep synthesis
├── response_quality_monitor.py  # Quality assessment
├── deep_reasoner.py      # Clinical interview
├── proactive_monitor.py  # Follow-up scheduling
├── curemate_memory.py    # Vertex AI memory
├── api.py                # FastAPI server
├── main.py               # CLI entry point
└── test/
    ├── test_hybrid_search.py
    └── test_comprehensive.py
```

## License

[Your License Here]

## Support

For issues and questions, please open an issue on GitHub.
