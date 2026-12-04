import asyncio
import time
from datetime import datetime, timezone
import feedparser
import httpx
import yfinance as yf
from backend.schemas import MarketQuote, NewsItem
from backend.schemas import MarketQuote, NewsItem

# Core DAX 40 keyword -> XETRA ticker mapping
DAX_ENTITY_MAP: dict[str, tuple[str, str]] = {
    "sap": ("SAP.DE", "SAP SE"),
    "siemens": ("SIE.DE", "Siemens AG"),
    "allianz": ("ALV.DE", "Allianz SE"),
    "airbus": ("AIR.DE", "Airbus SE"),
    "deutsche telekom": ("DTE.DE", "Deutsche Telekom AG"),
    "telekom": ("DTE.DE", "Deutsche Telekom AG"),
    "münchener rück": ("MUV2.DE", "Munich Re"),
    "munich re": ("MUV2.DE", "Munich Re"),
    "mercedes": ("MBG.DE", "Mercedes-Benz Group AG"),
    "bmw": ("BMW.DE", "Bayerische Motoren Werke AG"),
    "volkswagen": ("VOW3.DE", "Volkswagen AG"),
    "vw": ("VOW3.DE", "Volkswagen AG"),
    "rheinmetall": ("RHM.DE", "Rheinmetall AG"),
    "infineon": ("IFX.DE", "Infineon Technologies AG"),
    "basf": ("BAS.DE", "BASF SE"),
    "bayer": ("BAYN.DE", "Bayer AG"),
    "deutsche bank": ("DBK.DE", "Deutsche Bank AG"),
    "commerzbank": ("CBK.DE", "Commerzbank AG"),
    "adidas": ("ADS.DE", "adidas AG"),
    "e.on": ("EOAN.DE", "E.ON SE"),
    "rwe": ("RWE.DE", "RWE AG"),
    "dhl": ("DHL.DE", "Deutsche Post AG"),
}

FINANZEN_FEEDS = [
    "https://www.finanzen.net/rss/news",
    "https://www.finanzen.net/rss/analysen",
]


def _extract_tickers(text: str) -> list[str]:
    lowered = text.lower()
    found = {ticker for kw, (ticker, _) in DAX_ENTITY_MAP.items() if kw in lowered}
    return sorted(found)


async def fetch_finanzen_rss(limit: int = 12) -> list[NewsItem]:
    """Fetch and deduplicate live articles from Finanzen.net RSS feeds."""
    items: list[NewsItem] = []
    seen_links: set[str] = set()

    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True, headers=headers) as client:
        responses = await asyncio.gather(
            *(client.get(url) for url in FINANZEN_FEEDS), return_exceptions=True
        )

    for resp in responses:
        if isinstance(resp, Exception) or resp.status_code != 200:
            continue
        parsed = feedparser.parse(resp.text)
        for idx, entry in enumerate(parsed.entries):
            link = entry.get("link", "").strip()
            title = entry.get("title", "").strip()
            summary = entry.get("summary", "").strip()
            if not link or link in seen_links:
                continue
            seen_links.add(link)
            tickers = _extract_tickers(f"{title} {summary}")
            items.append(
                NewsItem(
                    id=f"art-{len(items)+1}",
                    title=title,
                    link=link,
                    published=entry.get("published", ""),
                    summary=summary[:400],
                    matched_tickers=tickers,
                )
            )
            if len(items) >= limit:
                return items
    return items


def _fetch_single_quote_sync(ticker: str, label: str) -> MarketQuote | None:
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period="5d", interval="1d")
        if hist.empty:
            return None
        latest = hist.iloc[-1]
        prev_close = hist.iloc[-2]["Close"] if len(hist) > 1 else latest["Open"]
        price = float(latest["Close"])
        change_pct = ((price - float(prev_close)) / float(prev_close)) * 100.0
        return MarketQuote(
            ticker=ticker,
            company_name=label,
            price_eur=round(price, 2),
            change_percent=round(change_pct, 2),
            day_high=round(float(latest["High"]), 2),
            day_low=round(float(latest["Low"]), 2),
            as_of=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        )
    except Exception:
        return None


async def fetch_dax_market_context(tickers: list[str]) -> tuple[MarketQuote | None, list[MarketQuote]]:
    """Fetch DAX (^GDAXI) + matched DAX constituent quotes concurrently."""
    ticker_to_name = {t: name for _, (t, name) in DAX_ENTITY_MAP.items()}
    unique_tickers = list(dict.fromkeys(tickers))[:6]  # Cap at 6 for low latency

    tasks = [asyncio.to_thread(_fetch_single_quote_sync, "^GDAXI", "DAX Performance-Index")]
    for t in unique_tickers:
        tasks.append(asyncio.to_thread(_fetch_single_quote_sync, t, ticker_to_name.get(t, t)))

    results = await asyncio.gather(*tasks)
    dax_quote = results[0]
    stock_quotes = [q for q in results[1:] if q is not None]
    return dax_quote, stock_quotes