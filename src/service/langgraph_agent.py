"""
graph.py — LangGraph RAG + Agent with strict grounding.

Routing logic (input_router decides everything):
  rag      → retriever → response_generator
                       → (miss) tool_selector [web_search]
  web      → tool_selector [web_search forced]
  datetime → tool_selector [datetime forced]
  direct   → response_generator (conversational)

No offer/confirmation loop. Web search fires automatically when needed.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal, Sequence, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from src.config.session_config import get_session_config
from src.service.llm_provider import LLMProvider
from src.service.vector_store import VectorStore
from src.service.tools import get_available_tools, web_search, get_current_datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ── Grounding prompts ──────────────────────────────────────────────────────────

_GROUNDING_BASE = """You are a strictly grounded AI assistant.

ABSOLUTE RULES — no exceptions:
1. Answer ONLY from the sources explicitly provided to you in this prompt.
2. NEVER use your training data, general knowledge, or assumptions to fill gaps.
3. If the provided sources do not contain enough information to answer, say:
   "I don't have enough information in the provided sources to answer this."
4. Do NOT speculate, infer beyond what is written, or guess.
5. Never say "typically", "usually", or "in general" — those signal training
   knowledge, which is forbidden.
"""

_RAG_ADDON = """
## Source: Retrieved document chunks
{context}

Answer using ONLY the chunks above.
If they do not contain the answer, say so explicitly — do not guess.
Cite which chunk supports your answer (e.g. "According to Chunk 2…").
"""

_TOOL_ADDON = """
## Source: Live tool result
The tool result appears above as a ToolMessage.
Base your entire answer on that result only.
Do not add anything from your own training knowledge.
"""

_CONVERSATIONAL_ADDON = """
## Mode: Conversational
This is a greeting, acknowledgement, or meta-question.
Respond naturally and briefly. Do not volunteer any facts or claims.
"""

# ── Route literals ─────────────────────────────────────────────────────────────
Route = Literal["rag", "web", "datetime", "direct"]


# ══════════════════════════════════════════════════════════════════════════════
# State
# ══════════════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    messages:       Annotated[Sequence[BaseMessage], add_messages]
    session_id:     str
    context:        str        # RAG chunks (empty when unused)
    next_step:      str        # which node fires next
    inferred_query: str        # refined, self-contained query
    answer_source:  str        # "rag" | "tool" | "conversational" | "none"
    forced_tool:    str        # "web_search" | "get_current_datetime" | ""


# ── Helpers ────────────────────────────────────────────────────────────────────

def _provider(state: AgentState) -> LLMProvider:
    return LLMProvider(get_session_config(state["session_id"]))


def _history_text(messages: list[BaseMessage], n: int = 6) -> str:
    recent = messages[-n:] if len(messages) > n else messages
    lines = []
    for m in recent[:-1]:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        if isinstance(m.content, str):
            lines.append(f"{role}: {m.content}")
    return "\n".join(lines)


def _last_user_message(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.content.strip() if isinstance(m.content, str) else ""
    return ""


# ══════════════════════════════════════════════════════════════════════════════
# NODE 1 — history_analyzer
# Refines raw user message into a self-contained query using conversation history.
# ══════════════════════════════════════════════════════════════════════════════

async def history_analyzer(state: AgentState) -> dict:
    logger.info("--- NODE: history_analyzer ---")
    provider     = _provider(state)
    messages     = list(state["messages"])
    last_user    = _last_user_message(messages)
    history_text = _history_text(messages)

    refined = (await provider.agenerate(
        "You are a query-refinement assistant for a retrieval pipeline.\n\n"
        "Given the conversation history and the latest user message, produce ONE "
        "self-contained search query capturing exactly what the user needs.\n\n"
        f"Conversation history:\n{history_text or '(none)'}\n\n"
        f"Latest user message: \"{last_user}\"\n\n"
        "Rules:\n"
        "- Resolve all pronouns and references using history.\n"
        "- For follow-ups, incorporate the topic from earlier turns.\n"
        "- If the message is purely conversational (greetings, thanks, ok, bye), "
        "output exactly: CONVERSATIONAL\n"
        "- Output ONLY the refined query or CONVERSATIONAL. Nothing else."
    )).strip()

    if refined.upper() == "CONVERSATIONAL":
        logger.info("Classified as CONVERSATIONAL.")
        return {
            "inferred_query": last_user,
            "next_step":      "response_generator",
            "answer_source":  "conversational",
            "forced_tool":    "",
        }

    logger.info(f"Refined query: '{refined}'")
    return {
        "inferred_query": refined or last_user,
        "next_step":      "input_router",
        "answer_source":  "none",
        "forced_tool":    "",
    }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 2 — input_router
# Decides the retrieval strategy for this query.
#
#   rag      → the query is likely answered by uploaded documents
#   web      → the query needs live / real-time / recent information
#   datetime → only asking for the current date or time
#   direct   → conversational (shouldn't reach here, but safe fallback)
# ══════════════════════════════════════════════════════════════════════════════

async def input_router(state: AgentState) -> dict:
    logger.info("--- NODE: input_router ---")
    provider = _provider(state)
    query    = state["inferred_query"]

    decision_raw = (await provider.agenerate(
        "You are a routing agent for a RAG + web-search assistant.\n\n"
        "Classify the query into exactly one category:\n\n"
        " datetime  — ONLY for pure date/time questions.\n\n"
        "  rag      — The query asks about content that is likely inside uploaded "
        "documents: company policies, product manuals, research papers, reports, "
        "or any specific domain knowledge the user may have provided.\n\n"
        "  web      — The query requires LIVE or RECENT information: current news, "
        "today's prices, sports scores, weather, real-time data, recent events, "
        "anything that changes frequently, or any topic the user clearly would NOT "
        "have uploaded as a document (e.g. 'who won the match last night').\n\n"
        "  datetime — The query asks ONLY about the current date, time, or day "
        "of week and nothing else.\n\n"
        "  direct   — Pure conversational filler with no information need.\n\n"
        "Routing rules:\n"
        "- Default to 'rag' when the query could plausibly be in a document.\n"
        "- Use 'web' when the answer MUST be fresh (today, latest, current, live).\n"
        "- Use 'web' for general knowledge questions not tied to any document "
        "(e.g. 'what is the capital of France', 'explain quantum computing').\n"
        "Reply with EXACTLY one word: rag  web  datetime  direct\n\n"
        f"Query: {query}\n"
        "Decision:"
    )).strip().lower().split()[0]

    # Normalise
    if decision_raw not in ("rag", "web", "datetime", "direct"):
        logger.warning(f"Unexpected router decision '{decision_raw}' — defaulting to rag.")
        decision_raw = "rag"

    logger.info(f"input_router → {decision_raw}")

    routing: dict = {"context": "", "forced_tool": ""}

    if decision_raw == "rag":
        routing["next_step"] = "retriever"

    elif decision_raw == "web":
        routing["next_step"]   = "tool_selector"
        routing["forced_tool"] = "web_search"
        routing["answer_source"] = "tool"

    elif decision_raw == "datetime":
        routing["next_step"]   = "tool_selector"
        routing["forced_tool"] = "get_current_datetime"
        routing["answer_source"] = "tool"

    else:  # direct
        routing["next_step"]   = "response_generator"
        routing["answer_source"] = "conversational"

    return routing


# ══════════════════════════════════════════════════════════════════════════════
# NODE 3 — retriever
# Queries the vector store. On miss, falls through to web search automatically.
# ══════════════════════════════════════════════════════════════════════════════

async def retriever(state: AgentState) -> dict:
    logger.info("--- NODE: retriever ---")
    config       = get_session_config(state["session_id"])
    vector_store = VectorStore(config)
    query        = state["inferred_query"]

    docs = await vector_store.aquery(query)
    context = "\n\n---\n\n".join(
        f"[Chunk {i + 1}]\n{doc.page_content}"
        for i, doc in enumerate(docs)
    ) if docs else ""

    logger.info(f"Retriever: {len(docs)} chunks for '{query}'")

    if context.strip():
        return {
            "context":       context,
            "next_step":     "response_generator",
            "answer_source": "rag",
            "forced_tool":   "",
        }

    # RAG miss → automatically fall through to web search
    logger.info("RAG miss — falling through to web search.")
    return {
        "context":       "",
        "next_step":     "tool_selector",
        "answer_source": "tool",
        "forced_tool":   "web_search",
    }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 4 — tool_selector
# Uses forced_tool when set (from router or RAG miss).
# Never lets the LLM answer from its own knowledge.
# ══════════════════════════════════════════════════════════════════════════════

async def tool_selector(state: AgentState) -> dict:
    logger.info("--- NODE: tool_selector ---")
    provider    = _provider(state)
    query       = state["inferred_query"]
    forced_tool = state.get("forced_tool", "")

    logger.info(f"tool_selector — forced_tool='{forced_tool}', query='{query}'")

    all_tools  = get_available_tools()
    tools_map  = {t.name: t for t in all_tools}

    # ── Fast path: tool is already decided (router or RAG miss) ───────────────
    if forced_tool and forced_tool in tools_map:
        tool_obj = tools_map[forced_tool]
        llm      = provider.get_llm().bind_tools([tool_obj], tool_choice=forced_tool)
        response = await llm.ainvoke([
            SystemMessage(content=(
                f"You MUST call the '{forced_tool}' tool. "
                "Do not answer from your own knowledge. "
                "Pass the user's query as the tool argument."
            )),
            HumanMessage(content=query),
        ])

    # ── Slow path: let the LLM pick (should be rare) ──────────────────────────
    else:
        llm = provider.get_llm().bind_tools(all_tools)
        response = await llm.ainvoke([
            SystemMessage(content=(
                "You MUST call one of the available tools.\n"
                "NEVER answer from your own knowledge or training data.\n\n"
                "Tool selection:\n"
                "  get_current_datetime → current date / time only\n"
                "  web_search           → everything else\n\n"
                "A plain-text answer without a tool call is NOT acceptable."
            )),
            HumanMessage(content=query),
        ])

    if not getattr(response, "tool_calls", None):
        logger.warning("tool_selector: no tool_calls returned — fallback.")
        return {"messages": [response], "next_step": "fallback_handler"}

    logger.info(f"Tool(s) selected: {[c['name'] for c in response.tool_calls]}")
    return {
        "messages":    [response],
        "next_step":   "tool_executor",
        "answer_source": "tool",
    }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 5 — tool_executor
# ══════════════════════════════════════════════════════════════════════════════

async def tool_executor(state: AgentState) -> dict:
    logger.info("--- NODE: tool_executor ---")
    tools        = {t.name: t for t in get_available_tools()}
    last_message = list(state["messages"])[-1]

    if not getattr(last_message, "tool_calls", None):
        logger.warning("tool_executor: no tool_calls on last message.")
        return {"next_step": "fallback_handler"}

    tool_messages = []
    for call in last_message.tool_calls:
        name = call["name"]
        logger.info(f"Executing '{name}' with args: {call['args']}")
        if name in tools:
            result = await tools[name].ainvoke(call["args"])
        else:
            result = f"[tool_executor] Unknown tool: '{name}'"
            logger.warning(result)
        tool_messages.append(
            ToolMessage(content=str(result), tool_call_id=call["id"])
        )

    return {"messages": tool_messages, "next_step": "response_generator"}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 6 — response_generator  ← STRICTLY GROUNDED
# Builds the final answer exclusively from RAG context or tool results.
# If no verified source exists, returns a hard-coded "I don't know."
# ══════════════════════════════════════════════════════════════════════════════

async def response_generator(state: AgentState) -> dict:
    logger.info("--- NODE: response_generator ---")
    provider      = _provider(state)
    llm           = provider.get_llm()
    answer_source = state.get("answer_source", "none")
    messages      = list(state["messages"])

    if answer_source == "rag" and state.get("context"):
        system_content = _GROUNDING_BASE + _RAG_ADDON.format(context=state["context"])

    elif answer_source == "tool":
        has_tool_result = any(isinstance(m, ToolMessage) for m in messages)
        if not has_tool_result:
            logger.warning("answer_source=tool but no ToolMessage in state.")
            return {"messages": [AIMessage(content=(
                "I tried to retrieve information but got no result. "
                "Please try again."
            ))]}
        system_content = _GROUNDING_BASE + _TOOL_ADDON

    elif answer_source == "conversational":
        system_content = _GROUNDING_BASE + _CONVERSATIONAL_ADDON

    else:
        # No source at all — hard refusal, no LLM call
        logger.info("No grounded source — returning explicit I-don't-know.")
        return {"messages": [AIMessage(content=(
            "I don't have enough information in the provided sources to answer this. "
            "Try uploading a relevant document or asking a question I can search the web for."
        ))]}

    response = await llm.ainvoke(
        [SystemMessage(content=system_content)] + messages
    )
    logger.info(f"response_generator done (source={answer_source})")
    return {"messages": [response]}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 7 — fallback_handler
# ══════════════════════════════════════════════════════════════════════════════

async def fallback_handler(state: AgentState) -> dict:
    logger.info("--- NODE: fallback_handler ---")
    return {"messages": [AIMessage(content=(
        "Something went wrong on my end. Could you try rephrasing your question?"
    ))]}


# ── Conditional edge helper ────────────────────────────────────────────────────

def route(state: AgentState) -> str:
    return state["next_step"]


# ══════════════════════════════════════════════════════════════════════════════
# GRAPH FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def get_agent_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("history_analyzer",   history_analyzer)
    workflow.add_node("input_router",       input_router)
    workflow.add_node("retriever",          retriever)
    workflow.add_node("tool_selector",      tool_selector)
    workflow.add_node("tool_executor",      tool_executor)
    workflow.add_node("response_generator", response_generator)
    workflow.add_node("fallback_handler",   fallback_handler)

    workflow.set_entry_point("history_analyzer")

    workflow.add_conditional_edges(
        "history_analyzer", route,
        {
            "input_router":       "input_router",
            "response_generator": "response_generator",
        },
    )
    workflow.add_conditional_edges(
        "input_router", route,
        {
            "retriever":          "retriever",
            "tool_selector":      "tool_selector",
            "response_generator": "response_generator",
        },
    )
    workflow.add_conditional_edges(
        "retriever", route,
        {
            "response_generator": "response_generator",
            "tool_selector":      "tool_selector",   # RAG miss → web search
        },
    )
    workflow.add_conditional_edges(
        "tool_selector", route,
        {
            "tool_executor":    "tool_executor",
            "fallback_handler": "fallback_handler",
        },
    )

    workflow.add_edge("tool_executor",      "response_generator")
    workflow.add_edge("response_generator", END)
    workflow.add_edge("fallback_handler",   END)

    return workflow.compile(checkpointer=MemorySaver())