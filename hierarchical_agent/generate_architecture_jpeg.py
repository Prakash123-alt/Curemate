"""
Generate an updated, comprehensive architecture diagram for the Hierarchical Medical Agent.

This creates a visual diagram showing all current components including:
- Deep Reasoner (triage, interview, diagnosis)
- Quality Monitor
- Memory Pipeline
- Wellness Worker
- Non-medical/Greeting detection paths

Requirements:
  - Node.js + mermaid-cli: npm install -g @mermaid-js/mermaid-cli
  - Pillow (optional): pip install pillow

Usage:
  python generate_architecture_jpeg.py
"""

import subprocess
import sys
import platform
from pathlib import Path


def render_mermaid_to_jpeg(mermaid_code: str, output_path: str):
    """Render a Mermaid diagram to a JPEG using mermaid-cli and Pillow."""
    temp_mmd = Path("temp_diagram.mmd")
    temp_mmd.write_text(mermaid_code, encoding="utf-8")

    mmdc_cmd = "mmdc.cmd" if platform.system() == "Windows" else "mmdc"
    png_output = Path(output_path)
    if png_output.suffix.lower() in {".jpg", ".jpeg"}:
        png_output = png_output.with_suffix(".png")

    try:
        subprocess.run([
            mmdc_cmd,
            "-i", str(temp_mmd),
            "-o", str(png_output),
            "-t", "dark",
            "-b", "#0f172a",
            "-e", "png",
            "--width", "2400"
        ], check=True)
        print(f"[OK] Diagram saved as {png_output}")

        if output_path.lower().endswith(('.jpg', '.jpeg')):
            try:
                from PIL import Image
                with Image.open(png_output) as img:
                    rgb = img.convert('RGB')
                    rgb.save(output_path, format='JPEG', quality=95)
                print(f"[OK] Converted to JPEG: {output_path}")
                png_output.unlink()
            except ImportError:
                print("[WARN] Pillow not installed; PNG output only.")
                print("   Install with: pip install pillow")

    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error rendering diagram: {e}")
        print("   Make sure mermaid-cli is installed:")
        print("   npm install -g @mermaid-js/mermaid-cli")
    finally:
        if temp_mmd.exists():
            temp_mmd.unlink()


if __name__ == "__main__":
    mermaid_code = '''
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#0b2c4a", "secondaryColor": "#3b82f6", "tertiaryColor": "#22c55e", "primaryTextColor": "#fff", "primaryBorderColor": "#64748b", "lineColor": "#94a3b8", "secondaryTextColor": "#fff", "tertiaryTextColor": "#fff", "fontFamily": "system-ui", "fontSize": "14px"}}}%%
flowchart TB
    START([START]):::startEnd
    PARALLEL["Parallel Execution"]:::parallel
    RISK["Risk Router\n(risk_router.py)"]:::router
    PLANNER["Planner\n(planner.py)"]:::planner
    ROUTE_PLANNER{"Route After Planner"}:::decision
    NON_MED["Non-Medical Handler"]:::special
    GREETING["Greeting Handler"]:::special
    WELLNESS["Wellness Worker\n(wellness_worker.py)"]:::worker
    BATCH["Batch Search\n(search_worker.py)"]:::search
    JOIN["Join Searches"]:::process
    ROUTE_JOIN{"Route After Join"}:::decision
    DISTILLER["Distiller\n(distiller.py)"]:::distill
    BARRIER["Final Barrier"]:::barrier
    ROUTE_SYNTH{"Route Synthesis"}:::decision
    SYNTH_FAST["Synthesizer Fast\n(synthesizer_fast.py)"]:::synth
    SYNTH_DEEP["Synthesizer Deep\n(synthesizer.py)"]:::synth
    QM["Quality Monitor\n(response_quality_monitor.py)"]:::quality
    ROUTE_QM{"Quality Check"}:::decision
    TRIAGE["Triage Node\n(deep_reasoner.py)"]:::deep
    ROUTE_TRIAGE{"Triage Decision"}:::decision
    INTERVIEW["Interview Node\n(up to 3 turns)"]:::deep
    USER_INPUT["User Input\n(interrupt/resume)"]:::user
    DIAGNOSIS["Diagnosis Node\n(deep_reasoner.py)"]:::deep
    MEMORY["Memory Extractor\n(curemate_memory.py)"]:::memory
    ROUTE_MEMORY{"Route Memory"}:::decision
    CLEANER["State Cleaner"]:::memory
    DEEP_ENV["Deep Research REPL\n(deep_reasoning_env.py)"]:::optional
    END([END]):::startEnd
    
    START --> PARALLEL
    PARALLEL --> RISK
    PARALLEL --> PLANNER
    PLANNER --> ROUTE_PLANNER
    ROUTE_PLANNER -->|Non-Medical| NON_MED
    ROUTE_PLANNER -->|Greeting| GREETING
    ROUTE_PLANNER -->|Wellness| WELLNESS
    ROUTE_PLANNER -->|Medical| BATCH
    BATCH --> JOIN
    WELLNESS --> JOIN
    JOIN --> ROUTE_JOIN
    ROUTE_JOIN -->|No Results| BARRIER
    ROUTE_JOIN -->|Has Results| DISTILLER
    DISTILLER --> BARRIER
    RISK --> BARRIER
    NON_MED --> BARRIER
    GREETING --> BARRIER
    BARRIER --> ROUTE_SYNTH
    ROUTE_SYNTH -->|Fast Lane| SYNTH_FAST
    ROUTE_SYNTH -->|Safety/Deep Lane| SYNTH_DEEP
    SYNTH_FAST --> QM
    SYNTH_DEEP --> QM
    QM --> ROUTE_QM
    ROUTE_QM -->|Response OK| MEMORY
    ROUTE_QM -->|Needs Deep Reasoning| TRIAGE
    TRIAGE --> ROUTE_TRIAGE
    ROUTE_TRIAGE -->|Direct| DIAGNOSIS
    ROUTE_TRIAGE -->|Interview| INTERVIEW
    INTERVIEW -->|interrupt| USER_INPUT
    USER_INPUT -->|resume answer| INTERVIEW
    INTERVIEW -->|Complete| DIAGNOSIS
    DIAGNOSIS --> MEMORY
    MEMORY --> ROUTE_MEMORY
    ROUTE_MEMORY -->|Cleanup| CLEANER
    ROUTE_MEMORY -->|Direct| END
    CLEANER --> END
    DIAGNOSIS -.->|Optional| DEEP_ENV
    
    classDef startEnd fill:#0f172a,stroke:#22c55e,stroke-width:4px,color:#fff
    classDef parallel fill:#1e293b,stroke:#64748b,stroke-width:2px,color:#fff
    classDef router fill:#3b82f6,stroke:#2563eb,stroke-width:2px,color:#fff
    classDef planner fill:#22c55e,stroke:#16a34a,stroke-width:2px,color:#fff
    classDef search fill:#8b5cf6,stroke:#7c3aed,stroke-width:2px,color:#fff
    classDef distill fill:#f59e0b,stroke:#d97706,stroke-width:2px,color:#000
    classDef barrier fill:#ef4444,stroke:#dc2626,stroke-width:2px,color:#fff
    classDef synth fill:#06b6d4,stroke:#0891b2,stroke-width:2px,color:#fff
    classDef quality fill:#ec4899,stroke:#db2777,stroke-width:2px,color:#fff
    classDef deep fill:#f97316,stroke:#ea580c,stroke-width:2px,color:#fff
    classDef memory fill:#14b8a6,stroke:#0d9488,stroke-width:2px,color:#fff
    classDef decision fill:#334155,stroke:#475569,stroke-width:2px,color:#fff,stroke-dasharray: 5 5
    classDef worker fill:#a855f7,stroke:#9333ea,stroke-width:2px,color:#fff
    classDef special fill:#64748b,stroke:#475569,stroke-width:2px,color:#fff
    classDef process fill:#475569,stroke:#334155,stroke-width:2px,color:#fff
    classDef user fill:#22c55e,stroke:#16a34a,stroke-width:3px,color:#fff
    classDef optional fill:#6366f1,stroke:#4f46e5,stroke-width:2px,color:#fff,stroke-dasharray: 3 3
'''

    output_path = "hierarchical_agent_architecture_complete.jpeg"
    render_mermaid_to_jpeg(mermaid_code, output_path)
    print(f"\n[OK] Architecture diagram saved to: {output_path}")

