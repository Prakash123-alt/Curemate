"""
Deep Reasoning Environment — Standalone Research Session for Post-Diagnosis Follow-ups.

Activated AFTER the main graph flow completes a deep reasoning diagnosis.
This is an isolated interactive REPL where the user can:
  1. Ask follow-up questions about their diagnosis
  2. Have the AI autonomously search Google for evidence
  3. Get web content extracted and synthesized
  4. Build a running clinical context with cited evidence

The environment runs OUTSIDE the LangGraph state graph to keep state clean.
User stays here until they type /exit, /back, or quit.
"""

import os
import re
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

from google import genai
from google.genai import types
from hierarchical_agent.llm_client import get_genai_client
from hierarchical_agent.curemate_memory import memory_bank

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_ID = "gemini-3.1-flash-lite-preview"

SAFETY_SETTINGS = [
    types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH",        threshold="OFF"),
    types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT",  threshold="OFF"),
    types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT",  threshold="OFF"),
    types.SafetySetting(category="HARM_CATEGORY_HARASSMENT",         threshold="OFF"),
]


# ── Session State ─────────────────────────────────────────────────────────────
@dataclass
class DeepResearchSession:
    """Tracks the entire deep research session state."""
    user_id: str
    original_query: str
    initial_diagnosis: str
    patient_profile: str = ""
    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    gathered_evidence: List[Dict[str, str]] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    
    def add_turn(self, role: str, content: str):
        self.conversation_history.append({"role": role, "content": content})
    
    def add_evidence(self, query: str, source: str, content: str):
        self.gathered_evidence.append({
            "query": query,
            "source": source,
            "content": content[:2000]
        })
        if source not in self.citations:
            self.citations.append(source)
    
    def get_context_summary(self) -> str:
        """Build a compact context string for LLM calls."""
        parts = []
        parts.append(f"Original Query: {self.original_query}")
        parts.append(f"Initial Diagnosis:\n{self.initial_diagnosis[:1500]}")
        
        if self.patient_profile:
            parts.append(f"Patient Profile:\n{self.patient_profile[:800]}")
        
        if self.gathered_evidence:
            evidence_text = "\n".join(
                f"[{i+1}] Source: {e['source']}\n{e['content'][:500]}"
                for i, e in enumerate(self.gathered_evidence[-5:])  # Last 5 pieces
            )
            parts.append(f"Research Evidence:\n{evidence_text}")
        
        if self.conversation_history:
            recent = self.conversation_history[-8:]  # Last 4 turns
            history_text = "\n".join(
                f"{'Patient' if t['role'] == 'user' else 'Sister Nani'}: {t['content'][:300]}"
                for t in recent
            )
            parts.append(f"Recent Conversation:\n{history_text}")
        
        return "\n\n".join(parts)


# ── Search Tools ──────────────────────────────────────────────────────────────

async def _search_google(query: str) -> List[Dict[str, str]]:
    """Execute a Google search via Serper API. Returns list of {title, link, snippet}."""
    import os
    serper_key = os.environ.get("SERPER_API_KEY")
    if not serper_key:
        return await _search_ddg(query)
    
    try:
        from langchain_community.utilities import GoogleSerperAPIWrapper
        search_tool = GoogleSerperAPIWrapper(k=5, type="search")
        results = await search_tool.aresults(query)
        
        parsed = []
        if isinstance(results, dict) and "organic" in results:
            for item in results["organic"][:5]:
                parsed.append({
                    "title": item.get("title", ""),
                    "link": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                })
        return parsed
    except Exception as e:
        print(f"  [Search Error] Serper: {e}")
        return await _search_ddg(query)


async def _search_ddg(query: str) -> List[Dict[str, str]]:
    """Fallback search via DuckDuckGo."""
    try:
        from langchain_community.tools import DuckDuckGoSearchResults
        tool = DuckDuckGoSearchResults(backend="text", max_results=5)
        raw = await tool.ainvoke(query + " medical guidelines")
        
        # DDG returns a string, parse out URLs
        urls = re.findall(r'link:\s*(https?://[^\s,\]]+)', raw) if isinstance(raw, str) else []
        snippets = re.findall(r'snippet:\s*([^,\]]+)', raw) if isinstance(raw, str) else []
        titles = re.findall(r'title:\s*([^,\]]+)', raw) if isinstance(raw, str) else []
        
        parsed = []
        for i in range(min(len(urls), 5)):
            parsed.append({
                "title": titles[i] if i < len(titles) else "",
                "link": urls[i] if i < len(urls) else "",
                "snippet": snippets[i] if i < len(snippets) else "",
            })
        
        # If no structured parsing worked, return raw as a single result
        if not parsed and isinstance(raw, str) and raw.strip():
            parsed.append({"title": "Search Results", "link": "", "snippet": raw[:500]})
        
        return parsed
    except Exception as e:
        print(f"  [Search Error] DDG: {e}")
        return []


async def _scrape_url(url: str, max_length: int = 3000) -> str:
    """Extract main text content from a URL using trafilatura."""
    try:
        import httpx
        import trafilatura
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        async with httpx.AsyncClient(headers=headers, timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            text = trafilatura.extract(response.text)
            if text:
                text = re.sub(r'\s+', ' ', text).strip()
                return text[:max_length]
    except Exception as e:
        print(f"  [Scrape Error] {url}: {e}")
    return ""


# ── LLM Router — Decides What Action to Take ─────────────────────────────────

async def _route_user_query(session: DeepResearchSession, user_input: str) -> Dict[str, Any]:
    """
    LLM decides the best action for the user's input:
    - "direct_answer" → answer from existing context
    - "search" → search the web first, then answer
    - "scrape" → extract content from a specific URL
    - "follow_up" → ask a clarifying question
    """
    client = get_genai_client()
    
    router_prompt = f"""You are Sister Nani's Research Assistant Router.

CONTEXT:
{session.get_context_summary()}

NEW USER INPUT: "{user_input}"

Decide the best action. Return ONLY a raw JSON object:
{{
  "action": "direct_answer" | "search" | "follow_up",
  "search_queries": ["query1", "query2"],  // Only if action is "search" (2-3 queries)
  "reason": "brief explanation"
}}

RULES:
- "direct_answer": Use when you already have enough context/evidence to answer well.
- "search": Use when the question needs new information, updated guidelines, drug info, or evidence not in context.
- "follow_up": Use ONLY when the question is completely ambiguous and you cannot even generate search queries.

Be biased toward "search" — this is a research environment. When in doubt, search.
Return ONLY the raw JSON. No markdown, no code fences."""

    config = types.GenerateContentConfig(
        temperature=0,
        system_instruction="You are a JSON-only routing engine. Output only valid JSON.",
        safety_settings=SAFETY_SETTINGS,
    )
    
    try:
        response = await client.aio.models.generate_content(
            model=MODEL_ID,
            contents=router_prompt,
            config=config,
        )
        text = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception as e:
        print(f"  [Router Error] {e}")
        # Default to search
        return {"action": "search", "search_queries": [user_input + " medical"], "reason": "Router fallback"}


import json


async def _generate_response(session: DeepResearchSession, user_input: str, extra_context: str = "") -> str:
    """Generate a clinical response using all available context."""
    client = get_genai_client()
    
    system_prompt = """You are Sister Nani, a caring and knowledgeable clinical AI specialist.
You are in Deep Research Mode — helping a patient understand their condition better.

RULES:
1. Be warm, empathetic, and thorough.
2. If you have research evidence, CITE it using [1], [2] numbered references.
3. Always distinguish between evidence-based facts and general guidance.
4. If you find concerning information, advise the patient to consult their doctor.
5. Keep responses scannable — use headers, bullets, and bold for key points.
6. If the patient asks about something dangerous, always prioritize safety.
7. End with a brief "💡 Want to know more about anything specific?" prompt."""

    full_context = session.get_context_summary()
    if extra_context:
        full_context += f"\n\nNEW RESEARCH FINDINGS:\n{extra_context}"
    
    prompt = f"""CONTEXT:
{full_context}

PATIENT'S QUESTION: {user_input}

Provide a thorough, evidence-based response."""

    config = types.GenerateContentConfig(
        temperature=0.3,
        max_output_tokens=4096,
        system_instruction=system_prompt,
        safety_settings=SAFETY_SETTINGS,
    )
    
    try:
        response = await client.aio.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=config,
        )
        return response.text.strip()
    except Exception as e:
        print(f"  [Response Error] {e}")
        return "I'm sorry, I'm having trouble generating a response. Could you rephrase your question?"


# ── Core Research Loop ────────────────────────────────────────────────────────

async def _handle_search_action(session: DeepResearchSession, user_input: str, search_queries: List[str]) -> str:
    """Execute searches, optionally scrape top results, and generate a response."""
    print(f"  🔍 Searching for: {search_queries}")
    
    all_search_results = []
    urls_to_scrape = []
    
    # Execute searches in parallel
    search_tasks = [_search_google(q) for q in search_queries[:3]]
    search_results = await asyncio.gather(*search_tasks, return_exceptions=True)
    
    for i, results in enumerate(search_results):
        if isinstance(results, Exception):
            continue
        for item in results:
            if item.get("snippet"):
                all_search_results.append(item)
                if item.get("link") and "youtube.com" not in item.get("link", ""):
                    urls_to_scrape.append(item["link"])
    
    # Scrape top 2 URLs for deeper content
    scraped_content = []
    unique_urls = list(dict.fromkeys(urls_to_scrape))[:2]
    if unique_urls:
        print(f"  📄 Extracting content from {len(unique_urls)} sources...")
        scrape_tasks = [_scrape_url(url) for url in unique_urls]
        scraped = await asyncio.gather(*scrape_tasks, return_exceptions=True)
        for url, content in zip(unique_urls, scraped):
            if isinstance(content, str) and content:
                scraped_content.append(f"[Source: {url}]\n{content}")
                session.add_evidence(search_queries[0], url, content)
    
    # Build context from search + scraped results
    evidence_text = ""
    if all_search_results:
        snippets = "\n".join(
            f"- {r['title']}: {r['snippet']} ({r['link']})"
            for r in all_search_results[:8]
        )
        evidence_text += f"Search Snippets:\n{snippets}\n\n"
    
    if scraped_content:
        evidence_text += "Extracted Web Content:\n" + "\n\n".join(scraped_content)
    
    if not evidence_text:
        evidence_text = "No search results found. Answering from existing knowledge."
    
    # Generate answer using search evidence
    return await _generate_response(session, user_input, extra_context=evidence_text)


# ── Main Session Runner ──────────────────────────────────────────────────────

EXIT_COMMANDS = {"/exit", "/back", "/quit", "quit", "exit", "bye", "goodbye"}

async def run_session(
    user_id: str,
    original_query: str,
    initial_diagnosis: str,
    patient_profile: str = "",
) -> None:
    """
    Launch the Deep Research Environment REPL.
    
    This runs as an interactive loop outside the LangGraph graph.
    The user stays here until they type /exit or /back.
    """
    session = DeepResearchSession(
        user_id=user_id,
        original_query=original_query,
        initial_diagnosis=initial_diagnosis,
        patient_profile=patient_profile or memory_bank.load_semantic_profile(user_id),
    )
    
    print("\n" + "═" * 60)
    print("  🧪 DEEP RESEARCH MODE — Sister Nani's Research Lab")
    print("═" * 60)
    print("  You're now in an enhanced research environment.")
    print("  I can search the web, extract medical articles, and")
    print("  provide evidence-based answers to your follow-up questions.")
    print()
    print("  Commands:")
    print("    /exit or /back  — Return to main chat")
    print("    /sources        — Show all citations gathered")
    print("    /evidence       — Show collected research evidence")
    print("═" * 60 + "\n")
    
    while True:
        try:
            user_input = input("  🔬 YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        
        if not user_input:
            continue
        
        # ── Meta Commands ──
        if user_input.lower() in EXIT_COMMANDS:
            print("\n  👋 Exiting Deep Research Mode. Take care!")
            print("─" * 60 + "\n")
            break
        
        if user_input.lower() == "/sources":
            if session.citations:
                print("\n  📚 Citations gathered this session:")
                for i, url in enumerate(session.citations, 1):
                    print(f"    [{i}] {url}")
                print()
            else:
                print("\n  📚 No citations gathered yet. Ask a question to start researching!\n")
            continue
        
        if user_input.lower() == "/evidence":
            if session.gathered_evidence:
                print(f"\n  🗂️  Evidence collected ({len(session.gathered_evidence)} items):")
                for i, ev in enumerate(session.gathered_evidence, 1):
                    print(f"    [{i}] Query: {ev['query'][:80]}")
                    print(f"        Source: {ev['source']}")
                    print(f"        Content: {ev['content'][:150]}...")
                    print()
            else:
                print("\n  🗂️  No evidence collected yet.\n")
            continue
        
        # ── Process User Input ──
        session.add_turn("user", user_input)
        
        # Route the query
        print("  🤔 Analyzing your question...")
        route = await _route_user_query(session, user_input)
        action = route.get("action", "search")
        
        if action == "search":
            search_queries = route.get("search_queries", [user_input + " medical"])
            response = await _handle_search_action(session, user_input, search_queries)
        
        elif action == "follow_up":
            # Generate a clarifying question
            response = await _generate_response(session, user_input)
        
        else:  # direct_answer
            response = await _generate_response(session, user_input)
        
        # Display response
        session.add_turn("assistant", response)
        
        print(f"\n{'─' * 60}")
        print(f"  🩺 SISTER NANI:")
        print(f"{'─' * 60}")
        print(f"  {response}")
        print(f"{'─' * 60}\n")
    
    # ── Save session to memory bank ──
    try:
        evidence_summary = f"Deep Research session ({len(session.gathered_evidence)} evidence items, {len(session.conversation_history)//2} turns)"
        if session.gathered_evidence:
            evidence_summary += ": " + ", ".join(
                e["query"][:50] for e in session.gathered_evidence[:3]
            )
        memory_bank.add_episode(user_id, evidence_summary)
        memory_bank.trigger_semantic_consolidation(user_id)
        print("  [Memory] Session saved to patient profile.")
    except Exception as e:
        print(f"  [Memory Warning] Could not save session: {e}")
