# Finanzen.net — AI DAX Investor Brief Engine

A production-oriented **FastAPI + LangGraph** prototype that ingests live financial news from **Finanzen.net RSS feeds**, enriches matched DAX 40 entities with deterministic **XETRA market quotes**, and synthesizes bilingual (**Deutsch / English**), strictly cited investor briefs with real-time latency and token-cost observability.

Built to demonstrate how an event-driven agentic workflow can bridge financial media reach with trustworthy, hallucination-resistant market intelligence.

---

## Key Capabilities

* **Live Finanzen.net RSS Ingestion:** Asynchronously fetches and deduplicates breaking news and analyst coverage from `finanzen.net/rss/news` and `finanzen.net/rss/analysen`.
* **Deterministic XETRA Market Grounding:** Resolves DAX 40 company mentions to XETRA tickers (e.g., `SAP.DE`, `RHM.DE`, `DBK.DE`, `SIE.DE`, `ALV.DE`) and fetches verified index (`^GDAXI`) and equity quotes via Python—ensuring the LLM never computes financial math or invents prices.
* **Strict Citation Allowlisting:** Validates every generated highlight's `source_url` against an in-memory allowlist of exact RSS links from the current run, eliminating fabricated citations or prompt leakage.
* **Bilingual Synthesis (`DE` / `EN`):** Generates institutional-grade German or English market briefs from German-language financial feeds while preserving verbatim source citations and regulatory non-advisory disclaimers (*keine Anlageberatung*).
* **Provider-Agnostic LLM Abstraction:** Works identically with low-latency cloud endpoints (**Groq**, **OpenRouter**, **OpenAI**) and private self-hosted inference servers (**OCI ARM `llama.cpp`**) via `.env` configuration.
* **Per-Node Observability & Unit Economics:** Tracks execution latency across every LangGraph node (`ingest` → `enrich` → `synthesize`) alongside prompt/completion token counts and per-request inference cost (`USD`).
* **Decoupled Microservice Architecture:** Separates the stateless FastAPI JSON REST API (`backend/`) from the thin Streamlit client (`frontend/`), making the backend immediately consumable by a React/TypeScript web frontend.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client["Presentation Layer (Decoupled GUI)"]
        UI["Streamlit Dashboard<br/>frontend/ui.py"]
    end
    subgraph API["API Gateway Layer"]
        FA["FastAPI REST Service<br/>GET /api/v1/dax-brief<br/>backend/main.py"]
    end
    subgraph Agent["Stateful LangGraph Workflow (backend/graph.py)"]
        N1["Node 1: ingest_finanzen_rss<br/>Async HTTPX + Feedparser<br/>Entity & Ticker Extraction"]
        N2["Node 2: enrich_xetra_quotes<br/>Concurrent yfinance Lookup<br/>DAX + Matched Tickers"]
        N3["Node 3: synthesize_cited_brief<br/>Structured JSON Synthesis<br/>URL Allowlist Verification"]
        N1 --> N2 --> N3
    end
    subgraph External["Data & Inference Providers"]
        RSS[("Finanzen.net RSS<br/>news & analysen")]
        YF[("Yahoo Finance / XETRA<br/>5-Day Close & Range")]
        LLM{{"OpenAI-Compatible LLM<br/>Groq gpt-oss-120b<br/>or Local OCI llama.cpp"}}
    end
    UI <-->|"JSON / OpenAPI"| FA
    FA --> N1
    N1 <-->|"XML Feeds"| RSS
    N2 <-->|"Market Quotes"| YF
    N3 <-->|"Prompt + Grounded Context"| LLM
    N3 -->|"BriefResponse + Telemetry"| FA

```
