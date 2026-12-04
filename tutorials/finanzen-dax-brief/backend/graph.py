import json
import re
import os
import time
from typing import Literal, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from backend.schemas import InvestorBrief, MarketQuote, NewsItem, NodeMetric
from backend.tools import fetch_dax_market_context, fetch_finanzen_rss


class AgentState(TypedDict):
    language: Literal["de", "en"]
    news_items: list[NewsItem]
    dax_index: MarketQuote | None
    constituent_quotes: list[MarketQuote]
    brief: InvestorBrief | None
    node_metrics: list[NodeMetric]
    prompt_tokens: int
    completion_tokens: int


def _build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("MODEL_NAME", "qwen/qwen3.6-27b"),
        api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
        temperature=0.1,
        max_tokens=4600,
    )


async def ingest_rss_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    items = await fetch_finanzen_rss(limit=8)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    metrics = list(state.get("node_metrics", []))
    metrics.append(NodeMetric(node="ingest_finanzen_rss", latency_ms=elapsed_ms))
    return {"news_items": items, "node_metrics": metrics}


async def enrich_market_data_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    matched = [t for item in state["news_items"] for t in item.matched_tickers]
    # Fallback to heavyweight DAX leaders if RSS headlines had no direct ticker match
    if not matched:
        matched = ["SAP.DE", "SIE.DE", "ALV.DE", "RHM.DE"]
    dax_quote, quotes = await fetch_dax_market_context(matched)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    metrics = list(state.get("node_metrics", []))
    metrics.append(NodeMetric(node="enrich_xetra_quotes", latency_ms=elapsed_ms))
    return {
        "dax_index": dax_quote,
        "constituent_quotes": quotes,
        "node_metrics": metrics,
    }



async def synthesize_brief_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    lang_label = "German (Deutsch)" if state["language"] == "de" else "English"
    valid_urls = {n.link: n.title for n in state["news_items"]}

    quotes_block = "\n".join(
        f"- {q.company_name} ({q.ticker}): {q.price_eur} EUR ({q.change_percent:+}%, Range: {q.day_low}-{q.day_high})"
        for q in ([state["dax_index"]] + state["constituent_quotes"] if state["dax_index"] else state["constituent_quotes"])
    ) or "No live quote feed available."

    news_block = "\n".join(
        f"[{n.id}] Title: {n.title}\nURL: {n.link}\nTickers: {', '.join(n.matched_tickers) or 'General Market'}\nSnippet: {n.summary}"
        for n in state["news_items"][:8]
    )

    system_prompt = (
        "You are a senior financial editor at Finanzen.net. "
        f"Write a concise, grounded investor brief in {lang_label} and output ONLY a raw JSON object (no markdown fences, no commentary).\n"
        "REQUIRED JSON FORMAT:\n"
        '{"market_pulse": "2 sentences summarizing DAX move and key news themes", '
        '"highlights": [{"headline": "1-sentence analytical takeaway", "sentiment": "bullish|bearish|neutral", '
        '"related_tickers": ["SAP.DE"], "source_title": "Exact RSS title", "source_url": "Exact RSS URL"}], '
        '"risk_watch": "1-2 clean sentences on market risks without raw IDs or URLs", '
        '"disclaimer": "Regulatory non-advisory note"}\n'
        "STRICT RULES:\n"
        "1. Create 3-4 highlights. ONLY include a ticker in `related_tickers` if the article explicitly mentions that company; otherwise use [].\n"
        "2. `source_url` MUST be an exact URL from the RSS feed below (never a market quote).\n"
        "3. Never invent prices, percentages, or URLs."
    )

    user_prompt = f"### VERIFIED MARKET DATA\n{quotes_block}\n\n### LIVE FINANZEN.NET RSS FEED\n{news_block}"

    llm = _build_llm()
    raw_msg = await llm.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    content = raw_msg.content if isinstance(raw_msg.content, str) else str(raw_msg.content)
    # Strip <think>...</think> blocks or ```json fences if present
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE).strip()

    parsed_brief = InvestorBrief.model_validate_json(content)

    # Deterministic citation allowlist check
    verified_highlights = []
    for h in parsed_brief.highlights:
        if h.source_url in valid_urls:
            h.source_title = valid_urls[h.source_url]
            verified_highlights.append(h)
    if verified_highlights:
        parsed_brief.highlights = verified_highlights

    usage = getattr(raw_msg, "usage_metadata", None) or {}
    in_tok = usage.get("input_tokens", 0)
    out_tok = usage.get("output_tokens", 0)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    metrics = list(state.get("node_metrics", []))
    metrics.append(NodeMetric(node="synthesize_cited_brief", latency_ms=elapsed_ms))

    return {
        "brief": parsed_brief,
        "node_metrics": metrics,
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
    }


def compile_brief_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("ingest_rss", ingest_rss_node)
    workflow.add_node("enrich_market", enrich_market_data_node)
    workflow.add_node("synthesize_brief", synthesize_brief_node)

    workflow.add_edge(START, "ingest_rss")
    workflow.add_edge("ingest_rss", "enrich_market")
    workflow.add_edge("enrich_market", "synthesize_brief")
    workflow.add_edge("synthesize_brief", END)
    return workflow.compile()


brief_graph = compile_brief_graph()