"""
Cloud-ready LLM provider loader.

Priority order for API keys:
1. Optional runtime override passed by the UI (e.g. sidebar key input)
2. Streamlit Cloud / local `.streamlit/secrets.toml` (`st.secrets`)
3. Environment variables / `.env` (`GROQ_API_KEY`, `DEEPSEEK_API_KEY`)
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)

GROQ_MODEL = "openai/gpt-oss-120b"
DEEPSEEK_MODEL = "deepseek-chat"


def _read_secret(key: str) -> str:
    """Read a key from environment first, then Streamlit secrets if available."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val

    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


def detect_provider(
    groq_override: str = "",
    deepseek_override: str = "",
    preferred_provider: str = "",
) -> str:
    """Return active provider name: 'Groq', 'DeepSeek', or 'none'."""
    g_key = groq_override.strip() or _read_secret("GROQ_API_KEY")
    d_key = deepseek_override.strip() or _read_secret("DEEPSEEK_API_KEY")

    pref = (preferred_provider or _read_secret("LLM_PROVIDER")).strip().lower()
    if pref == "deepseek" and d_key:
        return "DeepSeek"
    if pref == "groq" and g_key:
        return "Groq"

    if g_key:
        return "Groq"
    if d_key:
        return "DeepSeek"
    return "none"


def get_llm(
    temperature: float = 0.2,
    max_tokens: int = 900,
    groq_override: str = "",
    deepseek_override: str = "",
    preferred_provider: str = "",
) -> Any:
    """Return a LangChain chat model ready for structured output or generation."""
    provider = detect_provider(
        groq_override=groq_override,
        deepseek_override=deepseek_override,
        preferred_provider=preferred_provider,
    )

    if provider == "Groq":
        from langchain_groq import ChatGroq
        key = groq_override.strip() or _read_secret("GROQ_API_KEY")
        return ChatGroq(
            model=GROQ_MODEL,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=4,
        )

    if provider == "DeepSeek":
        from langchain_deepseek import ChatDeepSeek
        key = deepseek_override.strip() or _read_secret("DEEPSEEK_API_KEY")
        return ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=3,
        )

    raise RuntimeError(
        "No LLM API key configured. Add GROQ_API_KEY or DEEPSEEK_API_KEY in "
        "Streamlit Secrets (.streamlit/secrets.toml) or .env."
    )
