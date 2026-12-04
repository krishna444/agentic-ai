import logging
import os
import time
from typing import Literal
from dotenv import load_dotenv
load_dotenv()  # Must run BEFORE importing backend.graph

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from backend.graph import brief_graph
from backend.schemas import BriefResponse, TelemetryMetrics

logger = logging.getLogger("unicorn.error")


app = FastAPI(
    title="Finanzen.net DAX AI Brief API",
    version="1.0.0",
    description="Stateless REST API wrapping a stateful LangGraph financial synthesis pipeline",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "model": os.getenv("MODEL_NAME", "qwen/qwen3.6-27b")}


@app.get("/api/v1/dax-brief", response_model=BriefResponse)
async def generate_dax_brief(
    lang: Literal["de", "en"] = Query("de", description="Target language: de or en")
):
    t0 = time.perf_counter()
    try:
        final_state = await brief_graph.ainvoke(
            {
                "language": lang,
                "news_items": [],
                "dax_index": None,
                "constituent_quotes": [],
                "brief": None,
                "node_metrics": [],
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        )
    except Exception as exc:
        logger.exception("Agent pipeline failed")
        raise HTTPException(status_code=502, detail=f"Agent pipeline failed: {exc}")

    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    in_tok = final_state["prompt_tokens"]
    out_tok = final_state["completion_tokens"]
    in_rate = float(os.getenv("INPUT_COST_PER_1M", "0.20"))
    out_rate = float(os.getenv("OUTPUT_COST_PER_1M", "0.60"))
    est_cost = round((in_tok / 1_000_000) * in_rate + (out_tok / 1_000_000) * out_rate, 6)

    telemetry = TelemetryMetrics(
        total_latency_ms=total_ms,
        node_breakdown=final_state["node_metrics"],
        model=os.getenv("MODEL_NAME", "qwen/qwen3.6-27b"),
        prompt_tokens=in_tok,
        completion_tokens=out_tok,
        total_tokens=in_tok + out_tok,
        estimated_cost_usd=est_cost,
    )

    return BriefResponse(
        language=lang,
        dax_index=final_state["dax_index"],
        constituent_quotes=final_state["constituent_quotes"],
        brief=final_state["brief"],
        telemetry=telemetry,
    )