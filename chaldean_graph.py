"""
Chaldean Numerology AI Agent — LangGraph Workflow.

Combines all Mission 6 LangGraph patterns into a multi-turn conversational agent:
1. AI Conditional Routing (Pydantic structured IntakePlan)
2. Deterministic Chaldean Domain Engine (no hallucinated arithmetic)
3. Parallel Fan-Out / Fan-In (3 concurrent analysis branches)
4. Human-in-the-Loop interrupt() + Command(resume=...) for Name Correction choice
5. Self-Critique Quality Loop (draft -> review -> rewrite with MAX_REVISIONS cap)
6. Persistent Checkpointing (SqliteSaver) across multi-turn conversations
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from chaldean_engine import (
    build_full_profile,
    evaluate_synastry,
    generate_name_candidates,
)
from llm_provider import get_llm

PASS_MARK = 7
MAX_REVISIONS = 2
TARGET_YEAR = 2026


# ------------------------------------------------------------------ Reducers
def add_or_reset(current: list[str] | None, update: list[str] | None) -> list[str]:
    """Accumulate parallel updates within a turn, or reset on '__RESET__' sentinel."""
    if update and update[0] == "__RESET__":
        return list(update[1:])
    return list(current or []) + list(update or [])


def int_add_or_reset(current: int | None, update: int | None) -> int:
    """Increment revision count within a turn, or reset when negative."""
    if update is not None and update < 0:
        return 0
    return (current or 0) + (update or 0)


# ------------------------------------------------------------------ Schemas
class IntakePlan(BaseModel):
    intent: Literal[
        "full_reading",
        "name_correction",
        "compatibility",
        "follow_up_qa",
        "general_chaldean",
        "needs_info",
    ] = Field(
        description=(
            "Route intent: "
            "'full_reading' when user wants a reading and name/DOB is given or saved; "
            "'name_correction' when user asks to optimize/tune/fix a personal or brand name spelling; "
            "'compatibility' when comparing two people or person vs brand/business; "
            "'follow_up_qa' when asking a follow-up about an already saved chart; "
            "'general_chaldean' for conceptual questions about Chaldean numerology rules/numbers; "
            "'needs_info' when user asks for a personal reading, compatibility, or name tuning without required details."
        )
    )
    full_name: str = Field(default="", description="Primary person's or brand's name if mentioned.")
    dob: str = Field(default="", description="Primary date of birth if mentioned (e.g. 14-08-1995).")
    partner_name: str = Field(default="", description="Second person's or brand's name for compatibility.")
    partner_dob: str = Field(default="", description="Second person's date of birth if mentioned.")
    goal: str = Field(default="general", description="User focus: career, business, relationships, spiritual, or general.")
    missing_reason: str = Field(default="", description="Short prompt if intent is needs_info.")


class QualityCheck(BaseModel):
    score: int = Field(description="Quality score from 1 to 10.")
    feedback: str = Field(description="One concise sentence on what to improve, or 'Strong and accurate.'")


# ------------------------------------------------------------------ Graph State
class ChaldeanState(TypedDict):
    messages: Annotated[list, add_messages]
    user_input: str
    intent: str
    goal: str
    missing_reason: str
    extracted_name: str
    extracted_dob: str
    partner_name: str
    partner_dob: str
    profile: dict[str, Any]
    partner_profile: dict[str, Any]
    synastry: dict[str, Any]
    candidates: list[dict[str, Any]]
    selected_candidate: str
    analyses: Annotated[list[str], add_or_reset]
    draft: str
    quality_score: int
    quality_feedback: str
    revisions: Annotated[int, int_add_or_reset]
    trace: Annotated[list[str], add_or_reset]
    final_reply: str


def _node_llm(config: RunnableConfig, temperature: float = 0.2, max_tokens: int = 850):
    cfg = (config or {}).get("configurable", {})
    return get_llm(
        temperature=temperature,
        max_tokens=max_tokens,
        groq_override=cfg.get("groq_key", ""),
        deepseek_override=cfg.get("deepseek_key", ""),
        preferred_provider=cfg.get("provider", ""),
    )


def _format_profile_summary(profile: dict[str, Any]) -> str:
    """Create a compact factual summary of the computed Chaldean chart for prompts."""
    if not profile:
        return "No chart computed yet."
    lines: list[str] = []
    name = profile.get("name")
    birth = profile.get("birth")
    harmonies = profile.get("harmonies", {})

    if name and name.get("input"):
        lines.append(
            f"Name: {name['input']} -> Full Compound {name['compound']}/{name['root']} "
            f"({name['compound_title']} [{name['compound_tone']}], Ruler: {name['planet']})"
        )
        if name.get("first_name"):
            fn = name["first_name"]
            lines.append(
                f"First Name: {fn['word']} -> Compound {fn['compound']}/{fn['root']} "
                f"({fn['compound_info']['title']})"
            )
        lines.append(
            f"Soul Vowel: {name['soul_vowel_compound']}/{name['soul_vowel_root']} | "
            f"Outer Consonant: {name['outer_consonant_compound']}/{name['outer_consonant_root']}"
        )
        word_parts = [f"{w['word']}: {w['letters']} = {w['compound']}/{w['root']}" for w in name.get("words", [])]
        if word_parts:
            lines.append("Letter Math: " + " ; ".join(word_parts))

    if birth:
        p_comp = f"{birth['psychic_compound']}/" if birth.get("psychic_compound") else ""
        lines.append(
            f"DOB: {birth['dob_formatted']} | "
            f"Psychic (Moolank): {p_comp}{birth['psychic_root']} ({birth['psychic_ruler']['planet']}) | "
            f"Destiny (Bhagyank): {birth['destiny_compound']}/{birth['destiny_root']} ({birth['destiny_ruler']['planet']})"
        )
        lines.append(
            f"Personal Year {birth['target_year']}: {birth['personal_year_compound']}/{birth['personal_year_root']} "
            f"({birth['personal_year_ruler']['planet']})"
        )

    if harmonies:
        lines.append("Planetary Harmonies: " + ", ".join(f"{k}={v}" for k, v in harmonies.items()))

    return "\n".join(lines)


# ------------------------------------------------------------------ Nodes
def intake_router(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Classify the user's message and extract name/DOB/partner entities."""
    llm = _node_llm(config, temperature=0.0, max_tokens=350)
    router = llm.with_structured_output(IntakePlan)

    existing_profile = state.get("profile") or {}
    has_saved_profile = bool(existing_profile.get("name") or existing_profile.get("birth"))
    saved_name = (existing_profile.get("name") or {}).get("input", "")
    saved_dob = (existing_profile.get("birth") or {}).get("dob_formatted", "")

    history_snippet = ""
    recent = (state.get("messages") or [])[-4:]
    if recent:
        history_snippet = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Oracle'}: {str(m.content)[:220]}"
            for m in recent
        )

    prompt = (
        "You are the intake router for a Chaldean Numerology AI Agent.\n"
        f"Saved chart in memory: has_profile={has_saved_profile}, name='{saved_name}', dob='{saved_dob}'.\n"
        f"Recent conversation:\n{history_snippet or '(none)'}\n\n"
        f"Latest user message:\n{state['user_input']}\n\n"
        "Classify the intent and extract any names, dates of birth, partner/brand names, and goal. "
        "If the user is asking about their existing chart (e.g. 'what about my career?' or 'tune my name') "
        "and already has a saved chart, do NOT classify as needs_info."
    )
    plan: IntakePlan = router.invoke(prompt)

    # Carry forward saved chart details when the user didn't restate them
    final_name = plan.full_name.strip() or saved_name
    final_dob = plan.dob.strip() or saved_dob
    intent = plan.intent

    # Deterministic safety guards so routing never stalls on missing inputs
    if intent == "full_reading" and not final_name and not final_dob:
        intent = "needs_info"
    elif intent == "name_correction" and not final_name:
        intent = "needs_info"
    elif intent == "compatibility" and not (plan.partner_name.strip() or plan.partner_dob.strip()):
        intent = "needs_info"
    elif intent == "follow_up_qa" and not has_saved_profile:
        if final_name or final_dob:
            intent = "full_reading"
        else:
            intent = "general_chaldean"

    return {
        "messages": [HumanMessage(content=state["user_input"])],
        "intent": intent,
        "goal": plan.goal or "general",
        "missing_reason": plan.missing_reason,
        "extracted_name": final_name,
        "extracted_dob": final_dob,
        "partner_name": plan.partner_name.strip(),
        "partner_dob": plan.partner_dob.strip(),
        "selected_candidate": "",
        "candidates": [],
        "quality_feedback": "",
        "quality_score": 0,
        "trace": [f"intake_router -> intent={intent}, goal={plan.goal or 'general'}"],
    }


def route_after_intake(state: ChaldeanState) -> str:
    intent = state.get("intent", "needs_info")
    if intent == "needs_info":
        return "ask_missing_info"
    if intent == "general_chaldean":
        return "answer_general"
    if intent == "follow_up_qa":
        return "answer_followup"
    return "compute_charts"


def ask_missing_info(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Politely request the missing Name / DOB / Partner details."""
    hint = state.get("missing_reason", "").strip()
    reply = (
        "To run an authentic **Chaldean Numerology** analysis, please share:\n\n"
        "- **Full Name** (the name you commonly go by, e.g., *Aarav Mehta*)\n"
        "- **Date of Birth** (e.g., *14-08-1995*)\n\n"
    )
    if hint:
        reply += f"*{hint}*\n\n"
    reply += (
        "You can also ask for **Name Correction** (e.g., *Optimize my name Aarav Mehta, DOB 14-08-1995*), "
        "**Partner/Brand Compatibility**, or any conceptual question about Chaldean numbers!"
    )
    return {
        "draft": reply,
        "final_reply": reply,
        "messages": [AIMessage(content=reply)],
        "trace": ["ask_missing_info -> requested name/DOB details"],
    }


def answer_general(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Answer conceptual Chaldean numerology questions."""
    llm = _node_llm(config, temperature=0.3, max_tokens=700)
    reply = llm.invoke(
        "You are an expert Chaldean Numerology scholar. Answer the user's question accurately.\n"
        "Remember: in authentic Chaldean Numerology, letters map strictly to 1-8 (9 is never assigned to letters), "
        "and compound double-digit numbers (like 14, 16, 19, 23, 24, 32) carry specific symbolic meaning.\n\n"
        f"User question: {state['user_input']}"
    )
    return {
        "draft": reply.content.strip(),
        "revisions": 1,
        "trace": ["answer_general -> drafted conceptual Chaldean reply"],
    }


def answer_followup(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Answer a follow-up question grounded in the persisted Chaldean chart."""
    llm = _node_llm(config, temperature=0.3, max_tokens=750)
    profile_text = _format_profile_summary(state.get("profile") or {})
    syn_text = json.dumps(state.get("synastry") or {}, indent=2) if state.get("synastry") else "None"
    selected = state.get("selected_candidate") or "None"

    reply = llm.invoke(
        "You are a warm, insightful Chaldean Numerology AI advisor continuing an active consultation.\n"
        "Use ONLY the verified Chaldean chart numbers below — never recompute or invent letter sums.\n\n"
        f"=== VERIFIED CHALDEAN CHART ===\n{profile_text}\n"
        f"=== SYNASTRY ===\n{syn_text}\n"
        f"=== SELECTED NAME SPELLING ===\n{selected}\n\n"
        f"User follow-up question: {state['user_input']}"
    )
    return {
        "draft": reply.content.strip(),
        "revisions": 1,
        "trace": ["answer_followup -> grounded in checkpointed profile"],
    }


def compute_charts(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Deterministic Chaldean math node before parallel AI branches."""
    profile = build_full_profile(
        name=state.get("extracted_name", ""),
        dob_str=state.get("extracted_dob", ""),
        target_year=TARGET_YEAR,
    )
    partner_profile: dict[str, Any] = {}
    synastry: dict[str, Any] = {}

    if state.get("partner_name") or state.get("partner_dob"):
        partner_profile = build_full_profile(
            name=state.get("partner_name", ""),
            dob_str=state.get("partner_dob", ""),
            target_year=TARGET_YEAR,
        )
        synastry = evaluate_synastry(profile, partner_profile)

    summary_bits = []
    if profile.get("name") and profile["name"].get("input"):
        n = profile["name"]
        summary_bits.append(f"Name {n['compound']}/{n['root']}")
    if profile.get("birth"):
        b = profile["birth"]
        summary_bits.append(f"Psychic {b['psychic_root']}, Destiny {b['destiny_root']}")
    if synastry:
        summary_bits.append(f"Synastry {synastry['compatibility_percent']}%")

    return {
        "profile": profile,
        "partner_profile": partner_profile,
        "synastry": synastry,
        "trace": [f"compute_charts -> {', '.join(summary_bits) or 'computed'}"],
    }


# ------------------------------------------------------------------ 3 Parallel Nodes
def analyze_birth(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Parallel Branch 1: Psychic (Moolank) & Destiny (Bhagyank) planetary analysis."""
    profile = state.get("profile") or {}
    birth = profile.get("birth")
    if not birth:
        return {
            "analyses": ["[Birth Numbers] Date of birth not provided; Psychic and Destiny planetary analysis skipped."],
            "trace": ["analyze_birth (parallel) -> skipped (no DOB)"],
        }

    llm = _node_llm(config, temperature=0.2, max_tokens=320)
    prompt = (
        "In 3 concise bullet points, interpret these exact Chaldean birth numbers:\n"
        f"- Psychic Number (Moolank): {birth['psychic_root']} ({birth['psychic_ruler']['planet']}, {birth['psychic_ruler']['archetype']})\n"
        f"- Destiny Number (Bhagyank): {birth['destiny_compound']}/{birth['destiny_root']} ({birth['destiny_ruler']['planet']})\n"
        f"- Psychic vs Destiny Harmony: {profile.get('harmonies', {}).get('psychic_vs_destiny', 'Neutral')}\n"
        f"- User Goal: {state.get('goal', 'general')}"
    )
    ans = llm.invoke(prompt)
    return {
        "analyses": [f"### Birth & Planetary Blueprint\n{ans.content.strip()}"],
        "trace": ["analyze_birth (parallel) -> complete"],
    }


def analyze_name(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Parallel Branch 2: Chaldean Name Compound, Soul Vowel & Outer Consonant analysis."""
    profile = state.get("profile") or {}
    name = profile.get("name")
    if not name or not name.get("input"):
        return {
            "analyses": ["[Name Vibration] Name not provided; Chaldean compound analysis skipped."],
            "trace": ["analyze_name (parallel) -> skipped (no name)"],
        }

    llm = _node_llm(config, temperature=0.2, max_tokens=350)
    harmonies = profile.get("harmonies", {})
    fn = name.get("first_name") or {}
    prompt = (
        "In 3 concise bullet points, interpret this exact Chaldean Name Vibration:\n"
        f"- Full Name: {name['input']} = Compound {name['compound']}/{name['root']} "
        f"({name['compound_title']} — {name['compound_meaning']})\n"
        f"- First Name: {fn.get('word', '')} = {fn.get('compound', '')}/{fn.get('root', '')}\n"
        f"- Soul Vowel: {name['soul_vowel_compound']}/{name['soul_vowel_root']} | "
        f"Outer Consonant: {name['outer_consonant_compound']}/{name['outer_consonant_root']}\n"
        f"- Name vs Psychic: {harmonies.get('full_name_vs_psychic', 'N/A')} | "
        f"Name vs Destiny: {harmonies.get('full_name_vs_destiny', 'N/A')}"
    )
    ans = llm.invoke(prompt)
    return {
        "analyses": [f"### Name Compound & Vibration\n{ans.content.strip()}"],
        "trace": ["analyze_name (parallel) -> complete"],
    }


def analyze_context(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Parallel Branch 3: Timing/Remedies OR Synastry OR Name Candidate Generation."""
    intent = state.get("intent", "full_reading")
    profile = state.get("profile") or {}

    if intent == "name_correction":
        name_input = (profile.get("name") or {}).get("input") or state.get("extracted_name", "")
        birth = profile.get("birth") or {}
        candidates = generate_name_candidates(
            full_name=name_input,
            psychic_root=birth.get("psychic_root"),
            destiny_root=birth.get("destiny_root"),
            max_results=4,
        )
        summary = "\n".join(
            f"- {c['candidate_name']}: Full {c['full_compound']}/{c['full_root']} ({c['full_title']}), "
            f"First {c['first_compound']}/{c['first_root']}, Psychic={c['psychic_match']}, Destiny={c['destiny_match']}"
            for c in candidates
        ) or "No stronger spelling adjustments needed; current spelling is already aligned."
        return {
            "candidates": candidates,
            "analyses": [f"### Verified Chaldean Spelling Candidates\n{summary}"],
            "trace": [f"analyze_context (parallel) -> generated {len(candidates)} verified candidates"],
        }

    if intent == "compatibility":
        syn = state.get("synastry") or {}
        partner = state.get("partner_profile") or {}
        llm = _node_llm(config, temperature=0.2, max_tokens=340)
        prompt = (
            "In 3 concise bullet points, interpret this Chaldean Compatibility / Synastry:\n"
            f"Primary: {_format_profile_summary(profile)}\n"
            f"Partner/Brand: {_format_profile_summary(partner)}\n"
            f"Synastry Matrix ({syn.get('compatibility_percent', 50)}%):\n"
            + "\n".join(f"- {c['pair']}: {c['relation']}" for c in syn.get("checks", []))
        )
        ans = llm.invoke(prompt)
        return {
            "analyses": [f"### Compatibility & Synastry\n{ans.content.strip()}"],
            "trace": [f"analyze_context (parallel) -> synastry {syn.get('compatibility_percent', 50)}%"],
        }

    # Default: full_reading -> 2026 Personal Year timing & practical remedies
    birth = profile.get("birth")
    if not birth:
        return {
            "analyses": ["### Timing & Remedies\nShare your Date of Birth to unlock your 2026 Personal Year & lucky days."],
            "trace": ["analyze_context (parallel) -> timing skipped (no DOB)"],
        }
    llm = _node_llm(config, temperature=0.2, max_tokens=300)
    pr = birth["psychic_ruler"]
    py_r = birth["personal_year_ruler"]
    prompt = (
        "In 3 concise bullet points, provide Chaldean timing and practical lifestyle alignments:\n"
        f"- {birth['target_year']} Personal Year: {birth['personal_year_compound']}/{birth['personal_year_root']} ({py_r['planet']}: {py_r['traits']})\n"
        f"- Lucky Days: {pr['lucky_days']}\n"
        f"- Favorable Colors: {pr['colors']}\n"
        f"- Goal: {state.get('goal', 'general')}"
    )
    ans = llm.invoke(prompt)
    return {
        "analyses": [f"### {birth['target_year']} Personal Year & Remedies\n{ans.content.strip()}"],
        "trace": ["analyze_context (parallel) -> timing & remedies complete"],
    }


def convergence_gate(state: ChaldeanState) -> dict[str, Any]:
    """Join point after the 3 parallel analytical branches."""
    return {"trace": ["convergence_gate -> all 3 parallel branches joined"]}


def route_after_parallel(state: ChaldeanState) -> str:
    if state.get("intent") == "name_correction" and state.get("candidates"):
        return "ask_name_choice"
    return "draft_response"


def ask_name_choice(state: ChaldeanState) -> dict[str, Any]:
    """Human-in-the-Loop pause: let the user pick a verified Chaldean spelling."""
    original = (state.get("profile") or {}).get("name", {}).get("input", state.get("extracted_name", ""))
    choice = interrupt({
        "type": "name_selection",
        "question": "Choose a Chaldean-harmonized spelling to finalize your transition guide:",
        "original_name": original,
        "candidates": state.get("candidates", []),
    })
    return {
        "selected_candidate": str(choice),
        "trace": [f"ask_name_choice (human interrupt) -> selected '{choice}'"],
    }


def draft_response(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Synthesize parallel findings, exact numbers, and any human choice into the reading."""
    llm = _node_llm(config, temperature=0.25, max_tokens=950)
    profile_text = _format_profile_summary(state.get("profile") or {})
    analyses_text = "\n\n".join(state.get("analyses") or [])
    selected = state.get("selected_candidate", "")
    feedback = state.get("quality_feedback", "")

    extra_note = ""
    if selected:
        extra_note += (
            f"\nIMPORTANT HUMAN CHOICE: The user selected '{selected}' from the candidate list. "
            "Celebrate their choice, compare its exact Chaldean compound/root to the original name, "
            "and give 3 practical steps to adopt it (signatures, social handles, daily affirmation)."
        )
    if feedback:
        extra_note += f"\n\nREVISION REQUIRED — Fix this critique from the quality reviewer: {feedback}"

    prompt = (
        "You are the Chaldean Oracle, a warm, authoritative, modern Chaldean Numerology AI advisor.\n"
        "Synthesize the verified chart and parallel analyses below into a clear, structured markdown response.\n"
        "STRICT RULES:\n"
        "1. Only cite numbers present in the Verified Chart / Parallel Analyses below — NEVER invent or recalculate sums.\n"
        "2. Highlight key Compound/Root pairs in bold (e.g., **24/6**).\n"
        "3. Keep tone empowering, practical, and tailored to the user's goal.\n\n"
        f"User Request: {state['user_input']}\n"
        f"Goal: {state.get('goal', 'general')}\n\n"
        f"=== VERIFIED CHALDEAN CHART ===\n{profile_text}\n\n"
        f"=== PARALLEL ANALYSES ===\n{analyses_text}\n"
        f"{extra_note}"
    )
    reply = llm.invoke(prompt)
    return {
        "draft": reply.content.strip(),
        "revisions": 1,
        "trace": [f"draft_response -> revision {state.get('revisions', 0) + 1} drafted"],
    }


def review_response(state: ChaldeanState, config: RunnableConfig) -> dict[str, Any]:
    """Self-critique node checking numeric grounding, completeness, and clarity."""
    llm = _node_llm(config, temperature=0.0, max_tokens=220)
    reviewer = llm.with_structured_output(QualityCheck)

    profile_text = _format_profile_summary(state.get("profile") or {})
    prompt = (
        "Audit this Chaldean Numerology draft response from 1 to 10.\n"
        "Criteria:\n"
        "- Directly answers the user's request/question.\n"
        "- Accurately reflects the computed Chaldean numbers (if a chart exists) without inventing wrong math.\n"
        "- Clear structure and actionable guidance.\n\n"
        f"User Request: {state['user_input']}\n"
        f"Verified Numbers:\n{profile_text}\n\n"
        f"Draft Response:\n{state['draft']}"
    )
    res: QualityCheck = reviewer.invoke(prompt)
    return {
        "quality_score": res.score,
        "quality_feedback": res.feedback,
        "trace": [f"review_response -> score {res.score}/10 ({res.feedback})"],
    }


def check_quality(state: ChaldeanState) -> str:
    if state.get("quality_score", 0) >= PASS_MARK:
        return "finalize_turn"
    if state.get("revisions", 0) >= MAX_REVISIONS:
        return "finalize_turn"
    return "draft_response"


def finalize_turn(state: ChaldeanState) -> dict[str, Any]:
    """Commit the final approved draft to conversation messages."""
    final_text = state.get("draft", "")
    return {
        "final_reply": final_text,
        "messages": [AIMessage(content=final_text)],
        "quality_feedback": "",
        "trace": ["finalize_turn -> committed to checkpointed chat history"],
    }


# ------------------------------------------------------------------ Graph Builder
def get_sqlite_path() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(base_dir, "chaldean_sessions.sqlite")
    try:
        with open(candidate, "a", encoding="utf-8"):
            pass
        return candidate
    except OSError:
        return os.path.join(tempfile.gettempdir(), "chaldean_sessions.sqlite")


def build_chaldean_graph():
    """Compile the full LangGraph workflow with SqliteSaver checkpointing."""
    builder = StateGraph(ChaldeanState)

    builder.add_node("intake_router", intake_router)
    builder.add_node("ask_missing_info", ask_missing_info)
    builder.add_node("answer_general", answer_general)
    builder.add_node("answer_followup", answer_followup)
    builder.add_node("compute_charts", compute_charts)
    builder.add_node("analyze_birth", analyze_birth)
    builder.add_node("analyze_name", analyze_name)
    builder.add_node("analyze_context", analyze_context)
    builder.add_node("convergence_gate", convergence_gate)
    builder.add_node("ask_name_choice", ask_name_choice)
    builder.add_node("draft_response", draft_response)
    builder.add_node("review_response", review_response)
    builder.add_node("finalize_turn", finalize_turn)

    builder.add_edge(START, "intake_router")
    builder.add_conditional_edges(
        "intake_router",
        route_after_intake,
        {
            "ask_missing_info": "ask_missing_info",
            "answer_general": "answer_general",
            "answer_followup": "answer_followup",
            "compute_charts": "compute_charts",
        },
    )

    builder.add_edge("ask_missing_info", END)
    builder.add_edge("answer_general", "review_response")
    builder.add_edge("answer_followup", "review_response")

    # Parallel fan-out from compute_charts -> 3 nodes -> convergence_gate
    builder.add_edge("compute_charts", "analyze_birth")
    builder.add_edge("compute_charts", "analyze_name")
    builder.add_edge("compute_charts", "analyze_context")
    builder.add_edge("analyze_birth", "convergence_gate")
    builder.add_edge("analyze_name", "convergence_gate")
    builder.add_edge("analyze_context", "convergence_gate")

    builder.add_conditional_edges(
        "convergence_gate",
        route_after_parallel,
        {
            "ask_name_choice": "ask_name_choice",
            "draft_response": "draft_response",
        },
    )
    builder.add_edge("ask_name_choice", "draft_response")
    builder.add_edge("draft_response", "review_response")
    builder.add_conditional_edges(
        "review_response",
        check_quality,
        {
            "draft_response": "draft_response",
            "finalize_turn": "finalize_turn",
        },
    )
    builder.add_edge("finalize_turn", END)

    try:
        db_path = get_sqlite_path()
        conn = sqlite3.connect(db_path, check_same_thread=False)
        checkpointer = SqliteSaver(conn)
    except Exception:
        checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)


def run_turn(
    graph,
    user_input: str,
    thread_id: str,
    configurable_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke one conversational turn, cleanly resetting per-turn accumulators."""
    cfg: dict[str, Any] = {"thread_id": thread_id}
    if configurable_extra:
        cfg.update(configurable_extra)

    payload = {
        "user_input": user_input,
        "analyses": ["__RESET__"],
        "trace": ["__RESET__"],
        "revisions": -1,
    }
    return graph.invoke(payload, {"configurable": cfg})


def resume_turn(
    graph,
    resume_value: Any,
    thread_id: str,
    configurable_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resume a paused human-in-the-loop interrupt."""
    cfg: dict[str, Any] = {"thread_id": thread_id}
    if configurable_extra:
        cfg.update(configurable_extra)
    return graph.invoke(Command(resume=resume_value), {"configurable": cfg})
