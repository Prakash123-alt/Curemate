"""
FastAPI server — Sister Nani Research API (Unified Graph).

Uses a SINGLE graph for both fast pipeline and deep reasoning.
Deep reasoning interview happens inline via LangGraph interrupt().
State persists across WebSocket reconnections via phone-based thread IDs
and SQLite checkpointing.
"""

import os
import asyncio
import json
from typing import Dict, Any
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from langgraph.errors import GraphInterrupt
from dotenv import load_dotenv

load_dotenv()

from hierarchical_agent.graph import get_graph_builder
from hierarchical_agent.firestore_checkpointer import get_firestore_checkpointer

app = FastAPI(title="Sister Nani Research Test API")

# Path to the existing index.html
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_PATH = os.path.join(BASE_DIR, "medical_ai_agent", "index.html")
@app.get("/", response_class=HTMLResponse)
async def serve_web_ui():
    """Serves the existing Sister Nani Web UI."""
    try:
        with open(FRONTEND_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<h1>Web UI not found.</h1><p>Expected index.html at {FRONTEND_PATH}</p>"

@app.get("/api/history")
async def get_web_history(phone: str):
    """Stub for history endpoint."""
    return {"history": []}

@app.post("/api/user")
async def create_user(phone: str):
    """Stub for user creation."""
    return {"status": "success"}

@app.delete("/api/user")
async def delete_user(phone: str):
    """Stub for user deletion."""
    return {"status": "success"}


@app.websocket("/api/chat/stream")
async def stream_web_chat(websocket: WebSocket):
    """
    WebSocket handler — single unified flow.
    """
    await websocket.accept()

    try:
        checkpointer = get_firestore_checkpointer()
        graph = get_graph_builder().compile(checkpointer=checkpointer)
        
        while True:
            data = await websocket.receive_json()
            query = data.get("message", "")
            phone = data.get("phone", "default_user")

            await websocket.send_json({"type": "log", "content": f"👤 USER: {query}"})

            # Use phone as persistent thread_id — state survives reconnections & restarts
            config = {"configurable": {"thread_id": f"session_{phone}"}}

            # Check if we're resuming an interrupted interview
            is_resume = False
            try:
                current_state = await graph.aget_state(config)
                if current_state and current_state.next:
                    # Graph is paused at an interrupt — resume with user's answer
                    is_resume = True
                    print(f"[API] Resuming interrupted graph for {phone} with answer: {query[:80]}...")
                    await websocket.send_json({"type": "log", "content": "🩺 Continuing Clinical Interview..."})
            except Exception as e:
                print(f"[API] State check error (starting fresh): {e}")

            if is_resume:
                # Resume the paused graph with the patient's answer
                input_payload = Command(resume=query)
            else:
                # Fresh query — start the pipeline from scratch
                await websocket.send_json({"type": "log", "content": "🚀 Initializing Parallel Research Agent..."})
                input_payload = {
                    "query": query,
                    "messages": [HumanMessage(content=query)],
                    "search_queries": [],
                    "search_results": [],
                    "ready_signals": 0,
                    "final_response": "",
                    "user_id": phone,
                }

            synthesis_streamed = False
            synthesis_done = False

            try:
                # Stream graph execution
                async for event in graph.astream_events(input_payload, config=config, version="v2"):
                    kind = event.get("event")
                    node_name = event.get("name", "")

                    graph_node = ""
                    if "metadata" in event:
                        graph_node = event["metadata"].get("langgraph_node", "")
                        node_name = graph_node or node_name

                    # Stream synthesizer/diagnosis tokens to chat
                    if kind == "on_chat_model_stream":
                        is_synthesizer = graph_node in ("synthesizer_fast", "synthesizer_deep", "diagnosis")
                        if is_synthesizer and not synthesis_done:
                            chunk_data = event.get("data", {}).get("chunk")
                            if chunk_data:
                                reasoning = getattr(chunk_data, 'additional_kwargs', {}).get('reasoning_content', '')
                                if reasoning:
                                    await websocket.send_json({"type": "log", "content": f"💭 Thinking: {reasoning}"})

                                content = getattr(chunk_data, 'content', '')
                                if content and isinstance(content, str):
                                    synthesis_streamed = True
                                    await websocket.send_json({"type": "chunk", "content": content})

                    elif kind == "on_chain_start":
                        if node_name not in ["", "RunnableSequence", "StateGraph", "__start__", "Pregel", "LocalStorageFileStore"]:
                            await websocket.send_json({"type": "log", "content": f"▶️ STARTED NODE: {node_name}..."})

                    elif kind == "on_chain_end":
                        if node_name not in ["", "RunnableSequence", "StateGraph", "__start__", "Pregel", "LocalStorageFileStore"]:
                            output_data = event.get("data", {}).get("output")
                            if output_data and isinstance(output_data, dict):

                                if node_name in ("synthesizer_fast", "synthesizer_deep", "diagnosis"):
                                    synthesis_done = True
                                    if not synthesis_streamed:
                                        final_response = output_data.get("final_response") or output_data.get("final_message", "")
                                        if final_response:
                                            await websocket.send_json({"type": "chunk", "content": final_response})

                                # Send filtered state updates to log panel
                                clean_out = {
                                    k: v for k, v in output_data.items()
                                    if k not in ["messages", "search_results", "search_queries",
                                                 "final_response", "final_message", "retrieved_patient_context",
                                                 "deep_reasoning_history", "clarification_questions"]
                                }
                                if clean_out:
                                    await websocket.send_json({"type": "log", "content": f"✅ FINISHED NODE: {node_name}\nSTATE UPDATES:\n{json.dumps(clean_out, indent=2)}"})

                # ── Graph finished or hit an interrupt ────────────────────────
                final_state = await graph.aget_state(config)
                final_vals = final_state.values if final_state else {}

                if final_state and final_state.next:
                    # Graph paused at an interview interrupt — send question to client
                    try:
                        if synthesis_done or synthesis_streamed:
                            await websocket.send_json({"type": "new_bubble"})

                        question = final_state.tasks[0].interrupts[0].value
                        turn = final_vals.get("interview_turn", "?")
                        await websocket.send_json({"type": "log", "content": f"💬 Interview Question (Turn {turn}/3)"})
                        await websocket.send_json({"type": "chunk", "content": str(question)})
                        await websocket.send_json({"type": "log", "content": "🩺 Please answer the question above to continue the clinical interview."})
                    except Exception as e:
                        print(f"[API] Error extracting interrupt: {e}")
                        await websocket.send_json({"type": "log", "content": f"⚠️ Interview error: {e}"})
                else:
                    # Graph completed normally
                    # Check for CoT reasoning to display
                    cot = final_vals.get("cot_reasoning", "")
                    if cot:
                        await websocket.send_json({"type": "log", "content": f"💭 Chain-of-Thought Reasoning:\n{cot}"})

                    if final_vals.get("deep_reasoning_complete"):
                        await websocket.send_json({"type": "log", "content": "✅ Deep Reasoning Diagnosis Complete."})

            except GraphInterrupt:
                # Fallback interrupt handling (shouldn't normally reach here with astream_events)
                try:
                    final_state = await graph.aget_state(config)
                    if final_state and final_state.tasks:
                        if synthesis_done or synthesis_streamed:
                            await websocket.send_json({"type": "new_bubble"})
                        question = final_state.tasks[0].interrupts[0].value
                        turn = final_state.values.get("interview_turn", "?")
                        await websocket.send_json({"type": "log", "content": f"💬 Interview Question (Turn {turn}/3)"})
                        await websocket.send_json({"type": "chunk", "content": str(question)})
                except Exception as e:
                    await websocket.send_json({"type": "log", "content": f"⚠️ Interrupt handling error: {e}"})

            except Exception as e:
                import traceback
                traceback.print_exc()
                await websocket.send_json({"type": "log", "content": f"❌ Error: {str(e)}"})

            await websocket.send_json({"type": "done"})

    except WebSocketDisconnect:
        print("WebSocket client disconnected (state persisted in SQLite)")
    except asyncio.CancelledError:
        print("WebSocket task cancelled (state persisted in SQLite)")
    except Exception as e:
        import traceback
        print(f"WebSocket Error: {e}")
        traceback.print_exc()
        try:
            await websocket.send_json({"type": "error", "content": str(e)})
        except:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
