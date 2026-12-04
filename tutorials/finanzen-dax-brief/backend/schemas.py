from typing import Literal
from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    id: str
    title:str
    link:str
    published: str
    summary: str
    matched_tickers: list[str] = Field(default_factory=list)
    
class MarketQuote(BaseModel):
    ticker: str
    company_name: str
    price_eur:float
    change_percent: float
    day_high: float
    day_low: float
    as_of: str

class CitedHighlight(BaseModel):
    headline: str = Field(description="Concise analytical takeaway in requested language")
    sentiment: Literal["bullish", "bearish", "neutral"]
    related_tickers: list[str]
    source_title: str = Field(description="Exact title from provided RSS feed")
    source_url: str = Field(description="Exact URL from provided RSS feed")
    
class InvestorBrief(BaseModel):
    market_pulse: str = Field(
        description="2-3 sentence executive summary of current DAX sentiment and price drivers"
    )
    highlights: list[CitedHighlight] = Field(
        min_length=1, max_length=5, description="Grounded, cited news-to-market insights"
    )
    risk_watch: str = Field(
        description="Key macro or sector risk derived strictly from the provided headlines"
    )
    disclaimer: str = Field(
        description="Standard WpIG/regulatory informational disclaimer in target language"
    )

class NodeMetric(BaseModel):
    node:str
    latency_ms: float

class TelemetryMetrics(BaseModel):
    total_latency_ms: float
    node_breakdown: list[NodeMetric]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    
class BriefResponse(BaseModel):
    language: Literal["de", "en"]
    dax_index: MarketQuote | None
    constituent_quotes: list[MarketQuote]
    brief: InvestorBrief
    telemetry: TelemetryMetrics
    
#CitedHighlight.model_rebuild()
#InvestorBrief.model_rebuild()
#BriefResponse.model_rebuild()