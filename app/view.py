import html
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from app.chat_service import PROVIDERS, ChatService, build_llm
from app.config import settings

st.set_page_config(page_title="Welcome to AI Chat", page_icon="🤖")
st.set_option("client.toolbarMode", "viewer")

_css_path = Path(__file__).parent / "style.css"
st.markdown(f"<style>{_css_path.read_text()}</style>", unsafe_allow_html=True)

# ---- Login gate ----
if not st.session_state.get("authenticated", False):
    st.title("🔒 Login")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", use_container_width=True)
    if submitted:
        expected = settings.users_map.get(username.strip())
        if expected is not None and password == expected:
            st.session_state.authenticated = True
            st.session_state.username = username.strip()
            st.rerun()
        else:
            st.error("Invalid username or password.")
    st.stop()

# ---- Sidebar: user + logout ----
with st.sidebar:
    st.title("Welcome to AI Chatbot")
    st.write(f"👤 **{st.session_state.username}**")
    col_new, col_out = st.columns(2)
    if col_new.button("🔄 New", use_container_width=True):
        username = st.session_state.username
        prev_session = st.session_state.get("session_num", 1)
        prev_provider = st.session_state.get(f"provider_{prev_session}")
        prev_model = st.session_state.get(f"model_{prev_session}_{prev_provider}")
        prev_search = st.session_state.get("use_web_search", False)
        session_num = prev_session + 1

        st.session_state.clear()
        st.session_state.authenticated = True
        st.session_state.username = username
        st.session_state.session_num = session_num
        st.session_state.use_web_search = prev_search
        if prev_provider:
            st.session_state[f"provider_{session_num}"] = prev_provider
        if prev_model:
            st.session_state[f"model_{session_num}_{prev_provider}"] = prev_model
        st.rerun()
    if col_out.button("🚪 Logout", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    st.divider()

# ---- Provider / Model selection ----
session_num = st.session_state.get("session_num", 1)
selected_provider = st.sidebar.selectbox(
    "Choose Provider:",
    options=list(PROVIDERS.keys()),
    index=0,
    key=f"provider_{session_num}",
)
provider_spec = PROVIDERS[selected_provider]

selected_model = st.sidebar.selectbox(
    "Choose Model:",
    options=provider_spec["models"],
    index=0,
    key=f"model_{session_num}_{selected_provider}",
)

# ---- Business logic (LLM + memory) ----
chat_service = st.session_state.setdefault("chat_service", ChatService())

llm_cache = st.session_state.setdefault("llm_cache", {})
llm_cache_key = f"{selected_provider}::{selected_model}"
if llm_cache_key not in llm_cache:
    llm_cache[llm_cache_key] = build_llm(selected_provider, selected_model)
base_llm = llm_cache[llm_cache_key]

st.sidebar.info(f"Model# **{selected_model}**")

use_web_search = st.sidebar.checkbox(
    "🌐 Auto web search (SearXNG)",
    value=st.session_state.get("use_web_search", False),
    key=f"web_search_{session_num}",
    help="Allows the model to search the web automatically only when current or post-cutoff facts are needed.",
)
st.session_state.use_web_search = use_web_search

THREAD_ID = f"user-{st.session_state.username}-session-{session_num}"


def _render_user_message(text: str):
    safe = html.escape(text)
    st.markdown(
        f"""
        <div style="display:flex;justify-content:flex-end;margin:0.25rem 0;">
            <div style="background:#D6FCFC;color:#1a1a1a;padding:0.55rem 0.95rem;font-size:1.10rem;
                        border-radius:1rem;max-width:75%;white-space:pre-wrap;">{safe}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_stats_line(stats: dict):
    out_tokens = stats.get("out_tokens", 0)
    elapsed = stats.get("elapsed", 0)
    in_tokens = stats.get("in_tokens")
    queries = stats.get("queries")
    line = (
        f"{out_tokens} tokens · {elapsed:.1f}s · {out_tokens / elapsed:.1f} tok/s"
        + (f" (prompt {in_tokens} tokens)" if in_tokens else "")
    )
    if queries:
        line += " · 🔍 " + " · ".join(html.escape(q) for q in queries)
    st.markdown(f"<small style='color:gray;'>{line}</small>", unsafe_allow_html=True)


# Render conversation history on rerun
current_history = chat_service.get_session_history(THREAD_ID)
msg_stats = st.session_state.get("msg_stats", {})
for i, msg in enumerate(current_history.messages):
    if msg.type == "human":
        _render_user_message(msg.content)
    else:
        with st.chat_message("assistant"):
            st.empty() # Slot [0]: matches search_status placeholder
            st.markdown(msg.content) # Slot [1]: message body
            if i in msg_stats:
                _render_stats_line(msg_stats[i]) # Slot [2]: stats footer
            else:
                st.empty()

if prompt := st.chat_input("What is on your mind?"):
    _render_user_message(prompt)

    with st.chat_message("assistant"):
        stats = {}
        search_status = st.empty() # Slot [0]

        def _on_search(q: str):
            search_status.caption(f"🔍 Searching SearXNG: **{html.escape(q)}**...")

        st.write_stream( # Slot [1]
            chat_service.stream(
                base_llm,
                prompt,
                THREAD_ID,
                stats,
                use_web_search=use_web_search,
                on_search=_on_search,
            )
        )
        search_status.empty()
        msg_stats = st.session_state.setdefault("msg_stats", {})
        msg_stats[len(current_history.messages) - 1] = stats
        _render_stats_line(stats) # Slot [2]