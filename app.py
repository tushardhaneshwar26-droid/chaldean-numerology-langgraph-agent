"""
Chaldean Oracle — LangGraph AI Agent Chatbot (Streamlit Edition).

Run locally:
    uv run streamlit run app.py
"""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from chaldean_engine import CHALDEAN_MAP
from chaldean_graph import build_chaldean_graph, resume_turn, run_turn
from llm_provider import detect_provider

st.set_page_config(
    page_title="Chaldean Oracle — LangGraph Numerology Agent",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .chaldean-card {
        background: rgba(255, 215, 128, 0.07);
        border: 1px solid rgba(255, 200, 90, 0.28);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    .badge-friendly {
        display: inline-block; padding: 2px 8px; border-radius: 999px;
        background: rgba(34, 197, 94, 0.18); color: #4ade80; font-size: 0.78rem; font-weight: 600;
    }
    .badge-neutral {
        display: inline-block; padding: 2px 8px; border-radius: 999px;
        background: rgba(250, 204, 21, 0.18); color: #facc15; font-size: 0.78rem; font-weight: 600;
    }
    .badge-challenging {
        display: inline-block; padding: 2px 8px; border-radius: 999px;
        background: rgba(244, 63, 94, 0.18); color: #fb7185; font-size: 0.78rem; font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_compiled_graph():
    return build_chaldean_graph()


@st.cache_data(show_spinner=False)
def get_graph_diagram_png(_graph) -> bytes | None:
    try:
        return _graph.get_graph().draw_mermaid_png()
    except Exception:
        return None


def _relation_badge(rel: str) -> str:
    cls = {
        "Friendly": "badge-friendly",
        "Neutral": "badge-neutral",
        "Challenging": "badge-challenging",
    }.get(rel, "badge-neutral")
    return f"<span class='{cls}'>{rel}</span>"


def _init_session_state():
    if "threads" not in st.session_state:
        st.session_state.threads = ["chaldean-session-1"]
    if "active_thread" not in st.session_state:
        st.session_state.active_thread = "chaldean-session-1"
    if "turn_meta" not in st.session_state:
        # Maps thread_id -> list of metadata dicts aligned with assistant messages
        st.session_state.turn_meta = {}
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = ""


def _get_thread_state(graph, thread_id: str) -> dict[str, Any]:
    try:
        snap = graph.get_state({"configurable": {"thread_id": thread_id}})
        return dict(snap.values) if snap and snap.values else {}
    except Exception:
        return {}


def _get_pending_interrupt(graph, thread_id: str) -> dict[str, Any] | None:
    try:
        snap = graph.get_state({"configurable": {"thread_id": thread_id}})
        if snap and snap.tasks:
            for task in snap.tasks:
                if getattr(task, "interrupts", None):
                    return task.interrupts[0].value
    except Exception:
        pass
    return None


def _handle_user_prompt(graph, prompt_text: str, thread_id: str, cfg_extra: dict[str, Any]):
    result = run_turn(graph, prompt_text, thread_id, configurable_extra=cfg_extra)
    if "__interrupt__" not in result:
        meta = {
            "intent": result.get("intent", ""),
            "trace": result.get("trace", []),
            "quality_score": result.get("quality_score", 0),
            "revisions": result.get("revisions", 0),
        }
        st.session_state.turn_meta.setdefault(thread_id, []).append(meta)


_init_session_state()
graph = get_compiled_graph()

# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.title("✨ Chaldean Oracle")
    st.caption("LangGraph Multi-Pattern AI Agent")

    with st.expander("🔑 Model & API Configuration", expanded=False):
        pref_provider = st.selectbox(
            "Preferred Provider",
            options=["Auto", "Groq", "DeepSeek"],
            index=0,
        )
        groq_input = st.text_input("GROQ_API_KEY (optional override)", type="password")
        deepseek_input = st.text_input("DEEPSEEK_API_KEY (optional override)", type="password")

    pref_arg = "" if pref_provider == "Auto" else pref_provider.lower()
    active_provider = detect_provider(
        groq_override=groq_input,
        deepseek_override=deepseek_input,
        preferred_provider=pref_arg,
    )
    cfg_extra = {
        "groq_key": groq_input,
        "deepseek_key": deepseek_input,
        "provider": pref_arg,
    }

    if active_provider == "none":
        st.error(
            "No API key found. Add `GROQ_API_KEY` or `DEEPSEEK_API_KEY` in "
            "Streamlit Secrets (`secrets.toml`) or paste one above."
        )
    else:
        st.success(f"Running on **{active_provider}**")

    st.divider()
    st.subheader("🧵 Consultation Threads")
    col_t1, col_t2 = st.columns([3, 1])
    with col_t1:
        selected_thread = st.selectbox(
            "Active Thread",
            options=st.session_state.threads,
            index=st.session_state.threads.index(st.session_state.active_thread),
            label_visibility="collapsed",
        )
        st.session_state.active_thread = selected_thread
    with col_t2:
        if st.button("New", use_container_width=True, help="Start a fresh Chaldean thread"):
            new_id = f"chaldean-{str(uuid.uuid4())[:6]}"
            st.session_state.threads.append(new_id)
            st.session_state.active_thread = new_id
            st.rerun()

    thread_id = st.session_state.active_thread
    thread_state = _get_thread_state(graph, thread_id)
    profile = thread_state.get("profile") or {}

    st.divider()
    st.subheader("🔮 Saved Chaldean Chart")
    if profile and (profile.get("name") or profile.get("birth")):
        name_info = profile.get("name") or {}
        birth_info = profile.get("birth") or {}
        harmonies = profile.get("harmonies") or {}

        if name_info.get("input"):
            st.markdown(
                f"<div class='chaldean-card'>"
                f"<strong>{name_info['input']}</strong><br>"
                f"Full Name: <b>{name_info['compound']}/{name_info['root']}</b> · {name_info['compound_title']}<br>"
                f"Ruler: {name_info['planet']}<br>"
                f"Soul Vowel: <b>{name_info['soul_vowel_compound']}/{name_info['soul_vowel_root']}</b> · "
                f"Outer: <b>{name_info['outer_consonant_compound']}/{name_info['outer_consonant_root']}</b>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if birth_info:
            p_comp = f"{birth_info['psychic_compound']}/" if birth_info.get("psychic_compound") else ""
            st.markdown(
                f"<div class='chaldean-card'>"
                f"DOB: <b>{birth_info['dob_formatted']}</b><br>"
                f"Psychic (Moolank): <b>{p_comp}{birth_info['psychic_root']}</b> ({birth_info['psychic_ruler']['planet']})<br>"
                f"Destiny (Bhagyank): <b>{birth_info['destiny_compound']}/{birth_info['destiny_root']}</b> ({birth_info['destiny_ruler']['planet']})<br>"
                f"{birth_info['target_year']} Personal Year: <b>{birth_info['personal_year_compound']}/{birth_info['personal_year_root']}</b>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if harmonies:
            harmony_html = "<br>".join(
                f"{k.replace('_', ' ').title()}: {_relation_badge(v)}"
                for k, v in harmonies.items()
            )
            st.markdown(harmony_html, unsafe_allow_html=True)

        if name_info.get("words"):
            with st.expander("Letter-by-Letter Chaldean Math"):
                for w in name_info["words"]:
                    st.caption(f"**{w['word']}**: `{w['letters']}` = **{w['compound']}/{w['root']}**")
    else:
        st.caption("No chart saved in this thread yet. Share your Name & DOB in chat!")

    with st.expander("🗺️ LangGraph Workflow Architecture"):
        png_bytes = get_graph_diagram_png(graph)
        if png_bytes:
            st.image(png_bytes, use_container_width=True)
        else:
            st.code(graph.get_graph().draw_mermaid(), language="mermaid")

    with st.expander("📜 Chaldean Letter Table (1–8)"):
        st.caption("Note: Number **9** is sacred in Chaldean Numerology and has no assigned letters.")
        groups: dict[int, list[str]] = {i: [] for i in range(1, 9)}
        for ch, num in CHALDEAN_MAP.items():
            groups[num].append(ch)
        for num, letters in groups.items():
            st.text(f"{num}: {' '.join(letters)}")


# ------------------------------------------------------------------ Main Chat UI
st.title("✨ Chaldean Numerology AI Agent")
st.caption(
    "Powered by **LangGraph** — AI Intent Routing · Deterministic Chaldean Engine · "
    "3-Way Parallel Analysis · Self-Critique Rewrite Loop · Human-in-the-Loop Name Selection · SQLite Memory"
)

# Quick prompt buttons
st.markdown("**Try an example workflow:**")
qcol1, qcol2, qcol3, qcol4 = st.columns(4)
examples = [
    ("🔮 Full Reading", "Give me a full Chaldean reading for Shridhar Joshi, DOB 14-08-1992, focused on career growth."),
    ("✍️ Name Tuning (HITL)", "Optimize my name spelling for business success: Aarav Mehta, DOB 07-11-1994."),
    ("🤝 Brand Synastry", "Check Chaldean compatibility between Riya Sharma (22-03-1996) and brand name Lumina Studio."),
    ("📖 Chaldean Lore", "Why does Chaldean Numerology exclude 9 from the alphabet, and what does compound 24 mean?"),
]
for col, (label, text) in zip([qcol1, qcol2, qcol3, qcol4], examples):
    with col:
        if st.button(label, use_container_width=True, disabled=(active_provider == "none")):
            st.session_state.queued_prompt = text

st.divider()

# Render checkpointed message history
messages = thread_state.get("messages") or []
if not messages:
    with st.chat_message("assistant", avatar="🔮"):
        st.markdown(
            "Welcome to the **Chaldean Oracle**. Share your **Full Name** and **Date of Birth** "
            "(for example, *Ananya Rao, DOB 19-05-1995*) for a full chart, ask for **Name Spelling Optimization** "
            "(you'll get to interactively choose your favorite tuned spelling!), or ask any **Chaldean Numerology** question."
        )

meta_list = st.session_state.turn_meta.get(thread_id, [])
assistant_idx = 0
for msg in messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user", avatar="🧑"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant", avatar="🔮"):
            st.markdown(msg.content)
            if assistant_idx < len(meta_list):
                m = meta_list[assistant_idx]
                if m.get("trace"):
                    label = f"LangGraph Trace · Intent: `{m.get('intent', 'n/a')}`"
                    if m.get("quality_score"):
                        label += f" · Quality: {m['quality_score']}/10 (Revisions: {m.get('revisions', 1)})"
                    with st.expander(label):
                        for step in m["trace"]:
                            st.markdown(f"- `{step}`")
        assistant_idx += 1

# Check if graph is currently paused on a Human-in-the-Loop interrupt()
pending = _get_pending_interrupt(graph, thread_id)
if pending and pending.get("type") == "name_selection":
    with st.container(border=True):
        st.subheader("⏸️ Human-in-the-Loop: Choose Your Chaldean Name Spelling")
        st.write(
            f"The LangGraph workflow paused at `ask_name_choice` (`interrupt()`). "
            f"Original name: **{pending.get('original_name', '')}**"
        )
        candidates = pending.get("candidates", [])
        cols = st.columns(min(len(candidates), 2) or 1)
        for idx, cand in enumerate(candidates):
            with cols[idx % len(cols)]:
                st.markdown(
                    f"**{cand['candidate_name']}**  \n"
                    f"Full: **{cand['full_compound']}/{cand['full_root']}** ({cand['full_title']})  \n"
                    f"First: `{cand['first_compound']}/{cand['first_root']}` · "
                    f"Psychic: `{cand['psychic_match']}` · Destiny: `{cand['destiny_match']}`"
                )
                if st.button(
                    f"Select '{cand['candidate_name']}'",
                    key=f"pick_{thread_id}_{idx}",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("Resuming LangGraph from checkpoint and drafting transition guide..."):
                        resumed = resume_turn(graph, cand["candidate_name"], thread_id, configurable_extra=cfg_extra)
                        st.session_state.turn_meta.setdefault(thread_id, []).append({
                            "intent": resumed.get("intent", "name_correction"),
                            "trace": resumed.get("trace", []),
                            "quality_score": resumed.get("quality_score", 0),
                            "revisions": resumed.get("revisions", 0),
                        })
                    st.rerun()

        if st.button("Keep Original Spelling", key=f"keep_{thread_id}", use_container_width=True):
            orig = pending.get("original_name", "Original Spelling")
            with st.spinner("Resuming LangGraph from checkpoint..."):
                resumed = resume_turn(graph, orig, thread_id, configurable_extra=cfg_extra)
                st.session_state.turn_meta.setdefault(thread_id, []).append({
                    "intent": resumed.get("intent", "name_correction"),
                    "trace": resumed.get("trace", []),
                    "quality_score": resumed.get("quality_score", 0),
                    "revisions": resumed.get("revisions", 0),
                })
            st.rerun()

# Chat input handling
user_prompt = st.chat_input(
    "Ask for a Chaldean reading, name optimization, compatibility, or follow-up...",
    disabled=(active_provider == "none" or pending is not None),
)

effective_prompt = st.session_state.queued_prompt or user_prompt
if st.session_state.queued_prompt:
    st.session_state.queued_prompt = ""

if effective_prompt:
    if active_provider == "none":
        st.warning("Please configure GROQ_API_KEY or DEEPSEEK_API_KEY first.")
    else:
        with st.chat_message("user", avatar="🧑"):
            st.markdown(effective_prompt)
        with st.spinner("Running LangGraph Chaldean workflow (routing, parallel checks, quality review)..."):
            try:
                _handle_user_prompt(graph, effective_prompt, thread_id, cfg_extra)
            except Exception as exc:
                st.error(f"Workflow error: {exc}")
            else:
                st.rerun()
