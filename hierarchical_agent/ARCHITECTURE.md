# Hierarchical Medical Agent - Complete Architecture

## System Overview

```mermaid
%%{init: {"theme": "dark", "themeVariables": {"primaryColor": "#0b2c4a", "secondaryColor": "#3b82f6", "tertiaryColor": "#22c55e", "borderRadius": "8px", "lineColor": "#64748b", "fontFamily": "system-ui", "fontSize": "14px"}}}%%
flowchart TB
    subgraph "User Interface Layer"
        CLI["CLI (main.py)"]
        API["FastAPI Server (api.py)"]
        WEB["Web Console (index.html)"]
    end

    subgraph "Graph Orchestration Layer"
        START(( ))
        END(( ))
        SG["StateGraph\n(LangGraph)"]
        CKPT[("SQLite\nCheckpointer")]
    end

    CLI --> API
    WEB --> API
    API --> SG
    CLI --> SG
    SG --> CKPT

    style START fill:#22c55e,stroke:#16a34a,stroke-width:3px
    style END fill:#ef4444,stroke:#dc2626,stroke-width:3px
```

---

## Complete Node Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#0b2c4a", "secondaryColor": "#3b82f6", "tertiaryColor": "#22c55e"}}}%%
flowchart TB
    START((START)) --> PARALLEL["Parallel Execution"]
    
    PARALLEL --> RISK["Risk Router\n(risk_router.py)"]
    PARALLEL --> PLANNER["Planner\n(planner.py)"]
    
    %% Planner routing
    PLANNER --> ROUTE_PLANNER{"Route After Planner"}
    ROUTE_PLANNER -->|Non-Medical| FINAL_BARRIER["Final Barrier"]
    ROUTE_PLANNER -->|Greeting| FINAL_BARRIER
    ROUTE_PLANNER -->|Wellness| WELLNESS["Wellness Worker\n(wellness_worker.py)"]
    ROUTE_PLANNER -->|Medical| BATCH_SEARCH["Batch Search\n(search_worker.py)"]
    
    %% Search pipeline
    BATCH_SEARCH --> JOIN["Join Searches\n(graph.py)"]
    WELLNESS --> JOIN
    
    JOIN --> ROUTE_JOIN{"Route After Join"}
    ROUTE_JOIN -->|No Results| FINAL_BARRIER
    ROUTE_JOIN -->|Has Results| DISTILLER["Distiller\n(distiller.py)"]
    
    DISTILLER --> FINAL_BARRIER
    RISK --> FINAL_BARRIER
    
    %% Synthesis routing
    FINAL_BARRIER --> ROUTE_SYNTH{"Route Final Synthesis"}
    ROUTE_SYNTH -->|Fast Lane| SYNTH_FAST["Synthesizer Fast\n(synthesizer_fast.py)"]
    ROUTE_SYNTH -->|Safety/Deep Lane| SYNTH_DEEP["Synthesizer Deep\n(synthesizer.py)"]
    
    %% Quality Monitor & Deep Reasoning
    SYNTH_FAST --> QM["Quality Monitor\n(response_quality_monitor.py)"]
    SYNTH_DEEP --> QM
    
    QM --> ROUTE_QM{"Route After QM"}
    ROUTE_QM -->|Response OK| MEMORY["Memory Extractor\n(curemate_memory.py)"]
    ROUTE_QM -->|Deep Reasoning Needed| TRIAGE["Triage\n(deep_reasoner.py)"]
    
    %% Deep reasoning flow
    TRIAGE --> ROUTE_TRIAGE{"Route After Triage"}
    ROUTE_TRIAGE -->|Direct Diagnosis| DIAGNOSIS["Diagnosis Node\n(deep_reasoner.py)"]
    ROUTE_TRIAGE -->|Interview Needed| INTERVIEW["Interview Node\n(deep_reasoner.py)"]
    
    INTERVIEW -->|Interrupt| USER_INPUT["User Input"]
    USER_INPUT --> INTERVIEW
    
    INTERVIEW --> ROUTE_INTERVIEW{"Continue Interview?"}
    ROUTE_INTERVIEW -->|More Questions| INTERVIEW
    ROUTE_INTERVIEW -->|Complete| DIAGNOSIS
    
    DIAGNOSIS --> MEMORY
    
    %% Memory pipeline
    MEMORY --> ROUTE_MEMORY{"Route After Memory"}
    ROUTE_MEMORY -->|Needs Cleanup| CLEANER["State Cleaner\n(curemate_memory.py)"]
    ROUTE_MEMORY -->|Direct| END((END))
    
    CLEANER --> END
    
    %% Deep reasoning environment
    subgraph "Optional: Deep Research Environment"
        DEEP_ENV["Deep Reasoning REPL\n(deep_reasoning_env.py)"]
    end
    
    DIAGNOSIS -.->|Optional Activation| DEEP_ENV
    
    %% Styling
    classDef startEnd fill:#0f172a,stroke:#22c55e,stroke-width:4px,color:#fff
    classDef router fill:#3b82f6,stroke:#2563eb,stroke-width:2px,color:#fff
    classDef planner fill:#22c55e,stroke:#16a34a,stroke-width:2px,color:#fff
    classDef search fill:#8b5cf6,stroke:#7c3aed,stroke-width:2px,color:#fff
    classDef distill fill:#f59e0b,stroke:#d97706,stroke-width:2px,color:#000
    classDef barrier fill:#ef4444,stroke:#dc2626,stroke-width:2px,color:#fff
    classDef synth fill:#06b6d4,stroke:#0891b2,stroke-width:2px,color:#fff
    classDef quality fill:#ec4899,stroke:#db2777,stroke-width:2px,color:#fff
    classDef deep fill:#f97316,stroke:#ea580c,stroke-width:2px,color:#fff
    classDef memory fill:#14b8a6,stroke:#0d9488,stroke-width:2px,color:#fff
    classDef decision fill:#64748b,stroke:#475569,stroke-width:2px,color:#fff
    classDef ui fill:#6366f1,stroke:#4f46e5,stroke-width:2px,color:#fff
    
    class START,END startEnd
    class RISK router
    class PLANNER planner
    class BATCH_SEARCH,WELLNESS search
    class DISTILLER,JOIN distill
    class FINAL_BARRIER barrier
    class SYNTH_FAST,SYNTH_DEEP synth
    class QM quality
    class TRIAGE,INTERVIEW,DIAGNOSIS deep
    class MEMORY,CLEANER memory
    class ROUTE_PLANNER,ROUTE_JOIN,ROUTE_SYNTH,ROUTE_QM,ROUTE_TRIAGE,ROUTE_INTERVIEW,ROUTE_MEMORY decision
```

---

## Data Flow: Medical Query

```mermaid
sequenceDiagram
    participant U as User
    participant P as Planner
    participant R as Risk Router
    participant S as Search Worker
    participant D as Distiller
    participant QM as Quality Monitor
    participant T as Triage
    participant I as Interview
    participant DG as Diagnosis
    participant M as Memory

    U->>P: "What are diabetes symptoms?"
    
    par Parallel Execution
        P->>P: Detect medical query
        P->>P: Generate search queries
    and
        R->>R: Classify lane (safety_check)
    end
    
    P->>S: Execute batch search
    S->>S: Serper + DuckDuckGo (parallel)
    S->>S: Scrape top 3 URLs
    S->>D: Search results
    
    D->>D: Distill key findings
    D->>P: Distilled brief
    
    Note over P,D: Synthesis phase
    
    alt Fast Lane
        P->>QM: Fast synthesizer response
    else Safety/Deep Lane
        P->>QM: Deep synthesizer response
    end
    
    QM->>QM: Evaluate response quality
    
    alt Deep Reasoning Triggered
        QM->>T: Activate deep reasoning
        T->>T: Analyze complexity
        T->>I: Needs interview
        
        loop Up to 3 turns
            I->>U: Ask clarifying question
            U->>I: Provide answer
        end
        
        I->>DG: Generate diagnosis
        DG->>M: Store diagnosis
    else Response Sufficient
        QM->>M: Extract & store memory
    end
    
    M->>U: Final response
```

---

## Data Flow: Non-Medical Query

```mermaid
sequenceDiagram
    participant U as User
    participant P as Planner
    participant S as Synthesizer
    participant M as Memory

    U->>P: "What's the capital of France?"
    
    P->>P: is_greeting() = False
    P->>P: is_medical_related() = False
    
    Note over P: Skip entire search pipeline!
    
    P->>S: is_non_medical = True
    S->>S: Return rejection message
    S->>M: Optional memory update
    M->>U: "I'm specialized in medical questions..."
    
    Note over U,M: Total time: ~100ms
```

---

## Component Details

### 1. Query Classification (planner.py)
```
Stage 1: Is Greeting?
  ├─ YES → Return empty search_queries (skip search)
  └─ NO → Continue to Stage 2

Stage 2: Is Medical?
  ├─ YES → Continue to Stage 3 (generate queries)
  └─ NO → Return is_non_medical=True + rejection message

Stage 3: Generate Search Queries
  └─ Use LLM to create 2-4 targeted search queries
```

### 2. Risk Router (risk_router.py)
```
Classifies queries into lanes:
- fast_track: General medical questions
- safety_check: Medication interactions
- deep_reasoning: Complex cases
```

### 3. Search Worker (search_worker.py)
```
For each query:
  ├─ Serper Search (Google + Medical domains)
  ├─ DuckDuckGo Search (Text + News)
  └─ Web Scraping (trafilatura on top 3 URLs)
All executed in parallel via asyncio.gather()
```

### 4. Deep Reasoner (deep_reasoner.py)
```
Triage Node:
  ├─ Direct Diagnosis (simple cases)
  └─ Interview (complex cases)

Interview Node:
  ├─ Interrupts graph for user input
  ├─ Up to 3 turns
  └─ Resume with Command(resume=answer)

Diagnosis Node:
  └─ Generates final clinical diagnosis
```

### 5. Memory Pipeline (curemate_memory.py)
```
Memory Extractor:
  ├─ Extract patient context
  ├─ Update vertex_memory_bank.json
  └─ Retrieve historical context

State Cleaner:
  └─ Cleanup graph state for next query
```

---

## File Structure

```
hierarchical_agent/
├── Core Graph
│   ├── graph.py              # Main LangGraph definition
│   ├── state.py              # AgentState TypedDict
│   └── main.py               # CLI entrypoint
│
├── Query Processing
│   ├── planner.py            # Query classification & routing
│   ├── risk_router.py        # Lane classification
│   └── fast_responder.py     # Quick responses
│
├── Search & Research
│   ├── workers/
│   │   ├── search_worker.py  # Batch search execution
│   │   └── wellness_worker.py # Wellness query handler
│   └── distiller.py          # Result synthesis
│
├── Response Generation
│   ├── synthesizer.py        # Deep synthesis
│   ├── synthesizer_fast.py   # Fast synthesis
│   └── response_quality_monitor.py  # Quality gating
│
├── Deep Reasoning
│   ├── deep_reasoner.py      # Triage/Interview/Diagnosis
│   └── deep_reasoning_env.py # Standalone REPL mode
│
├── Memory & Persistence
│   ├── curemate_memory.py    # Patient memory extraction
│   ├── checkpoints.db        # SQLite persistence
│   └── vertex_memory_bank.json  # Patient profiles
│
├── Infrastructure
│   ├── llm_client.py         # Connection pooling
│   ├── api.py                # FastAPI server
│   └── index.html            # Web console
│
└── Testing
    └── test/                 # Unit & integration tests
```

---

## Performance Characteristics

| Scenario | Time | Processing |
|----------|------|------------|
| Greeting | ~50-100ms | Skip search, instant response |
| Non-Medical | ~100ms | Keyword detection, rejection |
| Medical (Fast) | ~1-2 sec | Search + Fast synthesis |
| Medical (Deep) | ~3-5 sec | Search + Deep synthesis + Interview |

---

## Key Design Patterns

1. **Conditional Routing**: Planner determines path based on query type
2. **Parallel Execution**: Risk Router + Planner run simultaneously
3. **Interrupt-Resume**: Deep reasoner uses LangGraph interrupts for interviews
4. **Connection Pooling**: LLM clients cached for reuse
5. **Persistent State**: SQLite checkpoints survive restarts
6. **Multi-Modal Interface**: CLI, REST API, and WebSocket support
