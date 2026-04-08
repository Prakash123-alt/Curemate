"""
Generate architecture diagram using Graphviz (no npm required).

Requirements:
    pip install graphviz

For Windows, also install Graphviz binary:
    winget install graphviz
    OR download from: https://graphviz.org/download/

Usage:
    python generate_architecture_graphviz.py
"""

from graphviz import Digraph
import os


def create_architecture_diagram():
    """Create a comprehensive architecture diagram using Graphviz."""
    
    # Create directed graph
    dot = Digraph(
        name='HierarchicalMedicalAgent',
        format='png',
        graph_attr={
            'rankdir': 'TB',
            'bgcolor': '#0f172a',
            'fontname': 'Arial',
            'fontcolor': 'white',
            'fontsize': '14',
            'splines': 'ortho',
            'nodesep': '0.5',
            'ranksep': '0.8',
        },
        node_attr={
            'fontname': 'Arial',
            'fontsize': '11',
            'shape': 'box',
            'style': 'rounded,filled',
            'penwidth': '2',
        },
        edge_attr={
            'fontname': 'Arial',
            'fontsize': '10',
            'color': '#94a3b8',
            'penwidth': '1.5',
        }
    )
    
    # Color definitions
    colors = {
        'start_end': {'fill': '#0f172a', 'stroke': '#22c55e', 'font': 'white'},
        'router': {'fill': '#3b82f6', 'stroke': '#2563eb', 'font': 'white'},
        'planner': {'fill': '#22c55e', 'stroke': '#16a34a', 'font': 'white'},
        'search': {'fill': '#8b5cf6', 'stroke': '#7c3aed', 'font': 'white'},
        'distill': {'fill': '#f59e0b', 'stroke': '#d97706', 'font': 'black'},
        'barrier': {'fill': '#ef4444', 'stroke': '#dc2626', 'font': 'white'},
        'synth': {'fill': '#06b6d4', 'stroke': '#0891b2', 'font': 'white'},
        'quality': {'fill': '#ec4899', 'stroke': '#db2777', 'font': 'white'},
        'deep': {'fill': '#f97316', 'stroke': '#ea580c', 'font': 'white'},
        'memory': {'fill': '#14b8a6', 'stroke': '#0d9488', 'font': 'white'},
        'decision': {'fill': '#334155', 'stroke': '#475569', 'font': 'white'},
        'special': {'fill': '#64748b', 'stroke': '#475569', 'font': 'white'},
    }
    
    def add_node(name, label, color_key, shape='box'):
        c = colors[color_key]
        dot.node(name, label, 
                fillcolor=c['fill'], 
                color=c['stroke'],
                fontcolor=c['font'],
                shape=shape,
                penwidth='3' if color_key == 'start_end' else '2')
    
    def add_edge(src, dst, label='', style='solid'):
        dot.edge(src, dst, label, style=style)
    
    # ==================== NODES ====================
    
    # Start/End
    add_node('START', 'START', 'start_end', 'oval')
    add_node('END', 'END', 'start_end', 'oval')
    
    # Parallel execution
    add_node('PARALLEL', 'Parallel Execution', 'decision')
    
    # Risk Router & Planner
    add_node('RISK', 'Risk Router\n(risk_router.py)', 'router')
    add_node('PLANNER', 'Planner\n(planner.py)', 'planner')
    
    # Decision nodes
    add_node('ROUTE_PLANNER', 'Route After\nPlanner', 'decision', 'diamond')
    add_node('ROUTE_JOIN', 'Route After\nJoin', 'decision', 'diamond')
    add_node('ROUTE_SYNTH', 'Route\nSynthesis', 'decision', 'diamond')
    add_node('ROUTE_QM', 'Quality\nCheck', 'decision', 'diamond')
    add_node('ROUTE_TRIAGE', 'Triage\nDecision', 'decision', 'diamond')
    add_node('ROUTE_MEMORY', 'Route\nMemory', 'decision', 'diamond')
    
    # Fast paths
    add_node('NON_MED', 'Non-Medical\nHandler', 'special')
    add_node('GREETING', 'Greeting\nHandler', 'special')
    
    # Workers
    add_node('WELLNESS', 'Wellness Worker\n(wellness_worker.py)', 'search')
    add_node('BATCH', 'Batch Search\n(search_worker.py)', 'search')
    add_node('JOIN', 'Join Searches', 'distill')
    add_node('DISTILLER', 'Distiller\n(distiller.py)', 'distill')
    
    # Barrier & Synthesis
    add_node('BARRIER', 'Final Barrier', 'barrier')
    add_node('SYNTH_FAST', 'Synthesizer Fast\n(synthesizer_fast.py)', 'synth')
    add_node('SYNTH_DEEP', 'Synthesizer Deep\n(synthesizer.py)', 'synth')
    
    # Quality Monitor
    add_node('QM', 'Quality Monitor\n(response_quality_monitor.py)', 'quality')
    
    # Deep Reasoning
    add_node('TRIAGE', 'Triage Node\n(deep_reasoner.py)', 'deep')
    add_node('INTERVIEW', 'Interview Node\n(up to 3 turns)', 'deep')
    add_node('USER_INPUT', 'User Input\n(interrupt/resume)', 'planner')
    add_node('DIAGNOSIS', 'Diagnosis Node\n(deep_reasoner.py)', 'deep')
    
    # Memory
    add_node('MEMORY', 'Memory Extractor\n(curemate_memory.py)', 'memory')
    add_node('CLEANER', 'State Cleaner', 'memory')
    
    # Optional
    add_node('DEEP_ENV', 'Deep Research REPL\n(deep_reasoning_env.py)', 'decision')
    
    # ==================== EDGES ====================
    
    # Start -> Parallel
    add_edge('START', 'PARALLEL')
    
    # Parallel branches
    add_edge('PARALLEL', 'RISK')
    add_edge('PARALLEL', 'PLANNER')
    
    # Planner routing
    add_edge('PLANNER', 'ROUTE_PLANNER')
    add_edge('ROUTE_PLANNER', 'NON_MED', 'Non-Medical')
    add_edge('ROUTE_PLANNER', 'GREETING', 'Greeting')
    add_edge('ROUTE_PLANNER', 'WELLNESS', 'Wellness')
    add_edge('ROUTE_PLANNER', 'BATCH', 'Medical')
    
    # Search flow
    add_edge('BATCH', 'JOIN')
    add_edge('WELLNESS', 'JOIN')
    add_edge('JOIN', 'ROUTE_JOIN')
    add_edge('ROUTE_JOIN', 'BARRIER', 'No Results')
    add_edge('ROUTE_JOIN', 'DISTILLER', 'Has Results')
    add_edge('DISTILLER', 'BARRIER')
    
    # Risk to barrier
    add_edge('RISK', 'BARRIER')
    
    # Fast paths to barrier
    add_edge('NON_MED', 'BARRIER')
    add_edge('GREETING', 'BARRIER')
    
    # Synthesis
    add_edge('BARRIER', 'ROUTE_SYNTH')
    add_edge('ROUTE_SYNTH', 'SYNTH_FAST', 'Fast Lane')
    add_edge('ROUTE_SYNTH', 'SYNTH_DEEP', 'Safety/Deep')
    
    # Quality Monitor
    add_edge('SYNTH_FAST', 'QM')
    add_edge('SYNTH_DEEP', 'QM')
    add_edge('QM', 'ROUTE_QM')
    
    # Quality routing
    add_edge('ROUTE_QM', 'MEMORY', 'Response OK')
    add_edge('ROUTE_QM', 'TRIAGE', 'Needs Deep')
    
    # Deep reasoning
    add_edge('TRIAGE', 'ROUTE_TRIAGE')
    add_edge('ROUTE_TRIAGE', 'DIAGNOSIS', 'Direct')
    add_edge('ROUTE_TRIAGE', 'INTERVIEW', 'Interview')
    
    # Interview loop
    add_edge('INTERVIEW', 'USER_INPUT', 'interrupt()')
    add_edge('USER_INPUT', 'INTERVIEW', 'Command(resume)')
    add_edge('INTERVIEW', 'DIAGNOSIS', 'Complete')
    
    # Diagnosis to memory
    add_edge('DIAGNOSIS', 'MEMORY')
    
    # Optional deep env
    add_edge('DIAGNOSIS', 'DEEP_ENV', 'Optional', 'dashed')
    
    # Memory routing
    add_edge('MEMORY', 'ROUTE_MEMORY')
    add_edge('ROUTE_MEMORY', 'CLEANER', 'Cleanup')
    add_edge('ROUTE_MEMORY', 'END', 'Direct')
    add_edge('CLEANER', 'END')
    
    return dot


def main():
    """Generate the architecture diagram."""
    print("Generating Hierarchical Medical Agent Architecture Diagram...")
    print()
    
    try:
        dot = create_architecture_diagram()
        
        # Render to PNG
        output_file = 'hierarchical_agent_architecture_graphviz'
        dot.render(output_file, cleanup=True)
        
        print(f"[OK] Architecture diagram saved to: {output_file}.png")
        print()
        print("Diagram includes:")
        print("  - Start/End nodes")
        print("  - Risk Router (parallel with Planner)")
        print("  - Planner with 3-stage classification")
        print("  - Search Workers (Batch Search, Wellness)")
        print("  - Distiller and Final Barrier")
        print("  - Fast and Deep Synthesizers")
        print("  - Quality Monitor with routing")
        print("  - Deep Reasoning (Triage, Interview, Diagnosis)")
        print("  - Memory Pipeline (Extractor, Cleaner)")
        print("  - Optional Deep Research Environment")
        print()
        print("To view: Open", f"{output_file}.png")
        
    except ImportError as e:
        print(f"[ERROR] {e}")
        print()
        print("Please install graphviz:")
        print("  pip install graphviz")
        print()
        print("For Windows, also install Graphviz binary:")
        print("  winget install graphviz")
        print("  OR download from: https://graphviz.org/download/")
        print()
        print("Make sure to add Graphviz to your PATH after installation.")
    except Exception as e:
        print(f"[ERROR] {e}")


if __name__ == "__main__":
    main()
