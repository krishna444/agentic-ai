import os
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Finanzen.net AI DAX Brief", page_icon="📈", layout="wide")

st.title("📈 Finanzen.net — AI DAX Investor Brief")
st.caption("Decoupled Architecture: Streamlit UI → FastAPI REST → LangGraph + Live RSS + XETRA Grounding")

with st.sidebar:
    st.header("Configuration")
    lang = st.radio("Brief Language", options=["de", "en"], format_func=lambda x: "Deutsch (DE)" if x == "de" else "English (EN)")
    generate_btn = st.button("Generate Live Brief", type="primary", use_container_width=True)

    st.divider()
    try:
        health = httpx.get(f"{BACKEND_URL}/health", timeout=2.0).json()
        st.success(f"API Online • Model: `{health.get('model')}`")
    except Exception:
        st.error("FastAPI Backend Offline")

if generate_btn:
    with st.spinner("Ingesting Finanzen.net RSS & fetching XETRA quotes..."):
        try:
            resp = httpx.get(f"{BACKEND_URL}/api/v1/dax-brief", params={"lang": lang}, timeout=180.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"Backend request failed: {e}")
            st.stop()

    # 1. Observability & Unit Economics Row
    t = data["telemetry"]
    st.subheader("Observability & Unit Economics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Latency", f"{t['total_latency_ms']} ms")
    c2.metric("Prompt / Completion Tokens", f"{t['prompt_tokens']} / {t['completion_tokens']}")
    c3.metric("Est. Inference Cost", f"${t['estimated_cost_usd']:.6f}")
    c4.metric("Active Model", t["model"].split("/")[-1])

    node_trace = " → ".join(f"{n['node']} ({n['latency_ms']}ms)" for n in t["node_breakdown"])
    st.caption(f"**LangGraph Node Trace:** {node_trace}")

    st.divider()

    # 2. Verified XETRA Market Context
    st.subheader("Verified XETRA Market Context")
    quotes = ([data["dax_index"]] if data["dax_index"] else []) + data["constituent_quotes"]
    if quotes:
        q_cols = st.columns(min(len(quotes), 4))
        for idx, q in enumerate(quotes):
            with q_cols[idx % 4]:
                st.metric(
                    label=f"{q['ticker']} ({q['company_name']})",
                    value=f"{q['price_eur']:.2f} €",
                    delta=f"{q['change_percent']:+.2f}%",
                )

    # 3. Executive Market Pulse
    brief = data["brief"]
    st.info(f"**Market Pulse:** {brief['market_pulse']}")

    # 4. Cited Highlights
    st.subheader("Grounded News-to-Market Highlights")
    sentiment_badge = {"bullish": "🟢 BULLISH", "bearish": "🔴 BEARISH", "neutral": "⚪ NEUTRAL"}
    for h in brief["highlights"]:
        with st.container(border=True):
            tickers_str = ", ".join(h["related_tickers"]) if h["related_tickers"] else "DAX General"
            st.markdown(f"**{sentiment_badge.get(h['sentiment'], h['sentiment'])}** • `{tickers_str}`")
            st.write(h["headline"])
            st.markdown(f"Quelle: [{h['source_title']}]({h['source_url']})")

    # 5. Risk & Regulatory Disclaimer
    st.warning(f"**Risk Watch:** {brief['risk_watch']}")
    st.caption(f"*{brief['disclaimer']}*")