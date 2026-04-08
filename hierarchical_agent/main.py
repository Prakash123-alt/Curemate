"""
CLI entrypoint for the Unified Hierarchical Medical Agent.

Handles:
1. Multi-turn conversation via phone-based thread IDs
2. Deep reasoning interview interrupts inline
3. Deep Research Environment (REPL) after diagnosis if offered
"""

import os
import sys
import asyncio
import uuid
from pathlib import Path
from dotenv import load_dotenv
from langgraph.types import Command
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # kept for local fallback
from hierarchical_agent.firestore_checkpointer import get_firestore_checkpointer

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from hierarchical_agent.graph import get_graph_builder, DB_PATH

# Ensure Windows consoles can print UTF-8 safely
if sys.platform == "win32":
    import codecs
    try:
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, 'strict')
        if hasattr(sys.stderr, 'buffer'):
            sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, 'strict')
    except Exception:
        pass

load_dotenv()


async def run_graph(app, initial_state: dict, config: dict) -> dict:
    """
    Stream the graph to completion, handling Deep Reasoner interview interrupts.
    Returns the final state so we can check for deep reasoning env activation.
    
    NOTE: We do NOT print final_response during streaming because it may be 
    overwritten by deep reasoning. We only print at the very end.
    """
    input_payload = initial_state
    final_state = {}

    while True:
        try:
            async for step in app.astream(input_payload, config=config, stream_mode="updates"):
                for node_name, state_update in step.items():
                    print(f">>>> Finished Node: {node_name}")
                    final_state.update(state_update)
                    
                    # DON'T print final_response here - it may be overwritten by deep reasoning
                    # We'll print the final response at the end instead

            # Check if graph stopped at an interview interrupt
            state_snap = await app.aget_state(config)

            if state_snap and state_snap.next:
                # Graph paused at interview_node — get the question
                question = state_snap.tasks[0].interrupts[0].value
                turn = state_snap.values.get("interview_turn", "?")
                max_turns = 3

                print(f"\n{'─' * 60}")
                print(f"  💬 SISTER NANI [Q{turn}/{max_turns}]: {question}")
                print(f"{'─' * 60}")

                try:
                    patient_answer = input("  YOUR ANSWER: ").strip()
                except (EOFError, KeyboardInterrupt):
                    patient_answer = "[No answer provided]"

                if not patient_answer:
                    patient_answer = "[No answer provided]"

                print(f"{'─' * 60}\n")

                # Resume the graph with the patient's answer
                input_payload = Command(resume=patient_answer)
                continue

            # Graph finished normally — update final_state from checkpoint
            final_state.update(state_snap.values if state_snap else {})
            break

        except GraphInterrupt as exc:
            # Fallback interrupt handling
            interrupt_value = exc.args[0] if exc.args else {}

            if isinstance(interrupt_value, list) and interrupt_value:
                first = interrupt_value[0]
                interrupt_value = first.value if hasattr(first, "value") else first

            question = interrupt_value if isinstance(interrupt_value, str) else str(interrupt_value)
            turn = final_state.get("interview_turn", "?")

            print(f"\n{'─' * 60}")
            print(f"  💬 SISTER NANI [Q{turn}/3]: {question}")
            print(f"{'─' * 60}")

            try:
                patient_answer = input("  YOUR ANSWER: ").strip()
            except (EOFError, KeyboardInterrupt):
                patient_answer = "[No answer provided]"

            if not patient_answer:
                patient_answer = "[No answer provided]"

            print(f"{'─' * 60}\n")
            input_payload = Command(resume=patient_answer)

    # Print the final response at the very end (after all nodes complete)
    final = final_state.get("final_response", "")
    if final:
        print("\n" + "=" * 60)
        print("FINAL RESPONSE:")
        print("=" * 60)
        print(final)
        print("=" * 60 + "\n")

    return final_state


async def maybe_activate_deep_env(final_state: dict, original_query: str):
    """
    Check if deep reasoning environment (standalone REPL) should be offered.
    This is a BONUS interactive session after the diagnosis is delivered.
    """
    if not final_state.get("offer_deep_env", False):
        return
    
    print("\n" + "═" * 60)
    print("  🧪 Deep Research & Interview Mode Available!")
    print("  Sister Nani has completed the diagnosis.")
    print("  Enter this interactive mode to ask follow-up questions")
    print("  and let the AI research your specific condition further.")
    print("═" * 60)
    
    try:
        choice = input("  Enter Research Mode? (yes/no): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    
    if choice in ("yes", "y", "yeah", "sure", "ok", "okay"):
        from hierarchical_agent.deep_reasoning_env import run_session
        
        await run_session(
            user_id=final_state.get("user_id", "default_user"),
            original_query=original_query,
            initial_diagnosis=final_state.get("final_response", ""),
            patient_profile=final_state.get("retrieved_patient_context", ""),
        )
    else:
        print("  No problem! You can always ask another question.\n")


async def main():
    if not os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GOOGLE_CLOUD_API_KEY"):
        print("ERROR: GOOGLE_API_KEY or GOOGLE_CLOUD_API_KEY environment variable is missing.")
        return

    print("Initializing Unified Hierarchical Agent (Firestore persistent memory)...")

    checkpointer = get_firestore_checkpointer()
    app = get_graph_builder().compile(checkpointer=checkpointer)

    # ── Interactive multi-turn CLI ────────────────────────────────────────────
    print("\nHierarchical Medical Agent — CLI")
    print("Type your query and press Enter. Type 'exit' to quit.\n")

    # Use a fixed thread_id for CLI sessions so state persists across turns
    thread_id = "cli_session_default"

    while True:
        try:
            query = input("YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not query or query.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        print("\n" + "=" * 60)
        print(f"USER QUERY: {query}")
        print("=" * 60 + "\n")

        initial_state = {
            "query": query,
            "messages": [],
            "search_queries": [],
            "search_results": [],
            "ready_signals": 0,
            "is_non_medical": False,
            "non_medical_message": "",
            "lane": "",
            "lane_reason": "",
            "final_response": "",
            "user_id": "cli_user",
        }

        config = {"configurable": {"thread_id": thread_id}}
        final_state = await run_graph(app, initial_state, config)

        # Check if deep reasoning environment should be offered
        await maybe_activate_deep_env(final_state, query)


if __name__ == "__main__":
    asyncio.run(main())
