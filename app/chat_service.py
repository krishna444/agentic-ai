import logging
import time
from datetime import date
from typing import Iterator

import httpx
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)

PROVIDERS = {
    "OCI": {
        "models": [settings.OCI_MODEL_QWEN, settings.OCI_MODEL_GEMMA],
        "api_key": settings.OCI_LLM_API_KEY,
        "base_url": settings.OCI_LLM_BASE_URL,
        "disable_thinking": True,
        #"no_tools_models": [settings.OCI_MODEL_GEMMA],
    },
    "GROQ": {
        "models": [settings.GROQ_MODEL_OSS_120B, settings.GROQ_MODEL_OSS_20B],
        "api_key": settings.GROQ_API_KEY,
    },
    "GEMINI": {
        "models": [settings.GOOGLE_MODEL],
        "api_key": settings.GOOGLE_API_KEY,
        "base_url": settings.GOOGLE_BASE_URL,
    },
    "OPENROUTER": {
        "models": [settings.OPENROUTER_MODEL_DEEPSEEK, settings.OPENROUTER_MODEL_GLM],
        "api_key": settings.OPENROUTER_API_KEY,
        "base_url": settings.OPENROUTER_BASE_URL,
    },
}

UNSUPPORTED_TOOL_MODELS = {
    m for spec in PROVIDERS.values() for m in spec.get("no_tools_models", [])
}


class WebSearchInput(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Non-empty search query keywords to look up on the web.",
    )


def build_llm(provider_key: str, model: str):
    spec = PROVIDERS[provider_key]
    if provider_key == "GROQ":
        return ChatGroq(
            model=model,
            api_key=spec["api_key"],
            temperature=0.3,
            reasoning_effort="low",
        )
    if provider_key == "GEMINI":
        return ChatGoogleGenerativeAI(
            model=model,
            api_key=spec["api_key"],
            temperature=0.7,
            thinking_level="minimal",
        )
    extra_kwargs = {}
    if provider_key == "OCI":
        if spec.get("disable_thinking"):
            extra_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }
        extra_kwargs["temperature"] = None
    return ChatOpenAI(
        model=model,
        api_key=spec["api_key"],
        base_url=spec["base_url"],
        temperature=extra_kwargs.get("temperature", 0.2),
        stream_usage=True,
        **{k: v for k, v in extra_kwargs.items() if k != "temperature"},
    )


class ChatService:
    MAX_TOOL_ROUNDS = 3
    SEARCH_NUM_RESULTS = 3
    SEARCH_SNIPPET_CHARS = 250
    MAX_HISTORY_MESSAGES = 6

    def __init__(self):
        self.store: dict[str, ChatMessageHistory] = {}
        self._searx_host = settings.SEARXNG_BASE_URL.rstrip("/")
        self._search_tool_cached = self._build_search_tool()

    def _fix_link(self, link: str) -> str:
        if link.startswith("http:///") or link.startswith("/"):
            return f"{self._searx_host}/{link.removeprefix('http:///').lstrip('/')}"
        return link

    def _format_results(self, results: list[dict]) -> str:
        if not results:
            return "No results found."
        lines = []
        for r in results[: self.SEARCH_NUM_RESULTS]:
            title = r.get("title", "").strip()
            url = self._fix_link(r.get("url") or r.get("link") or "")
            snippet = (r.get("content") or r.get("snippet") or "").strip()[
                : self.SEARCH_SNIPPET_CHARS
            ]
            lines.append(f"- [{title}]({url}): {snippet}")
        return "\n".join(lines)

    def _execute_search(self, query: str) -> str:
        if not query:
            return "No query provided."
        logger.info("[WEB_SEARCH] q=%r", query)
        try:
            response = httpx.get(
                f"{self._searx_host}/search",
                params={"q": query, "format": "json", "language": "en"},
                headers={"X-Forwarded-For": "10.0.0.13"},
                timeout=8.0,
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            return self._format_results(results)
        except Exception as e:
            logger.warning("[WEB_SEARCH] failed: %s", e)
            return f"Search failed: {e}"

    def _build_search_tool(self):
        @tool(args_schema=WebSearchInput)
        def web_search(query: str) -> str:
            """Search the web for current or post-2024 facts, sports results, news,
            people, prices, and software versions."""
            return self._execute_search(query)

        return web_search

    def get_session_history(self, session_id: str) -> ChatMessageHistory:
        return self.store.setdefault(session_id, ChatMessageHistory())

    def _flatten_content(self, content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                block["text"]
                if isinstance(block, dict) and "text" in block
                else str(block)
                for block in content
            )
        return str(content)

    def _normalize_messages(self, messages, web_search_enabled: bool):
        today = date.today().isoformat()
        system_parts = [f"Current date: {today}."]
        if web_search_enabled:
            system_parts.append(
                "Always call `web_search` with a non-empty `query` string for events, "
                "sports results, news, releases, or facts after 2024 before answering. "
                "Never claim a post-2024 event has not happened without calling `web_search` first. "
                "For coding, math, or general concepts, answer directly."
            )
        elif settings.SYSTEM.strip():
            system_parts.append(settings.SYSTEM.strip())

        recent_messages = messages[-self.MAX_HISTORY_MESSAGES :]
        normalized = [SystemMessage(content="\n\n".join(system_parts))]
        normalized += [
            HumanMessage(content=self._flatten_content(m.content))
            if m.type == "human"
            else AIMessage(content=self._flatten_content(m.content))
            for m in recent_messages
        ]
        return normalized

    def _supports_tools(self, llm) -> bool:
        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "")
        return model_name not in UNSUPPORTED_TOOL_MODELS

    def _stream_once(self, runnable, messages: list):
        aggregated = None
        round_out = 0
        round_in = 0
        has_in = False
        chunks: list[str] = []

        for chunk in runnable.stream(messages):
            usage = getattr(chunk, "usage_metadata", None)
            if usage:
                if usage.get("output_tokens"):
                    round_out = usage["output_tokens"]
                if usage.get("input_tokens"):
                    round_in = usage["input_tokens"]
                    has_in = True
            aggregated = chunk if aggregated is None else aggregated + chunk
            if not getattr(chunk, "tool_call_chunks", None):
                text = self._flatten_content(chunk.content)
                if text:
                    chunks.append(text)
                    yield text, None

        yield "", (aggregated, "".join(chunks), round_out, round_in if has_in else None)

    def stream(
        self,
        llm,
        prompt: str,
        session_id: str,
        stats: dict,
        use_web_search: bool = False,
        on_search=None,
    ) -> Iterator[str]:
        can_search = use_web_search and self._supports_tools(llm)
        history = self.get_session_history(session_id)
        messages = self._normalize_messages(history.messages, can_search)
        messages.append(HumanMessage(content=prompt))

        start = time.perf_counter()
        total_out_tokens = 0
        total_in_tokens = 0
        has_in_tokens = False
        queries: list[str] = []
        search_results_log: list[str] = []

        if can_search:
            bind_kwargs = (
                {"parallel_tool_calls": False}
                if isinstance(llm, (ChatGroq, ChatOpenAI))
                else {}
            )
            active_llm = llm.bind_tools([self._search_tool_cached], **bind_kwargs)
        else:
            active_llm = llm

        answer_text = ""

        try:
            for _ in range(self.MAX_TOOL_ROUNDS):
                round_meta = None
                for text, meta in self._stream_once(active_llm, messages):
                    if text:
                        yield text
                    if meta is not None:
                        round_meta = meta

                aggregated, round_text, round_out, round_in = round_meta
                total_out_tokens += round_out
                if round_in is not None:
                    total_in_tokens += round_in
                    has_in_tokens = True

                tool_calls = getattr(aggregated, "tool_calls", None) or []
                if not tool_calls:
                    answer_text = round_text or self._flatten_content(
                        aggregated.content if aggregated else ""
                    )
                    break

                messages.append(aggregated)
                for tc in tool_calls:
                    tool_name = tc.get("name") or "web_search"
                    query = str((tc.get("args") or {}).get("query", "")).strip()
                    if query:
                        queries.append(query)
                        if on_search:
                            on_search(query)
                    result_text = self._execute_search(query)
                    search_results_log.append(f"Query: {query}\n{result_text}")
                    messages.append(
                        ToolMessage(
                            content=result_text,
                            tool_call_id=tc.get("id") or "",
                            name=tool_name,
                        )
                    )
        except Exception as exc:
            err_msg = str(exc)
            if (
                can_search
                and not answer_text
                and (
                    "tool_use_failed" in err_msg
                    or "Tool call validation failed" in err_msg
                )
            ):
                logger.warning(
                    "Provider tool validation failed (%s); retrying without tools.",
                    exc,
                )
            else:
                raise

        # Fallback: if model returned empty text after tool execution (e.g., Gemma 4 GGUF template)
        # or hit MAX_TOOL_ROUNDS, synthesize the final response using plain chat messages.
        if not answer_text.strip():
            fallback_messages = self._normalize_messages(
                history.messages, web_search_enabled=False
            )
            if search_results_log:
                joined_results = "\n\n".join(search_results_log)
                fallback_messages.append(
                    HumanMessage(
                        content=(
                            f"Question: {prompt}\n\n"
                            f"Web search results:\n{joined_results}\n\n"
                            "Answer the question concisely using the web search results above and cite source URLs."
                        )
                    )
                )
            else:
                fallback_messages.append(HumanMessage(content=prompt))

            round_meta = None
            for text, meta in self._stream_once(llm, fallback_messages):
                if text:
                    yield text
                if meta is not None:
                    round_meta = meta
            _, round_text, round_out, round_in = round_meta
            total_out_tokens += round_out
            if round_in is not None:
                total_in_tokens += round_in
                has_in_tokens = True
            answer_text = round_text

        history.add_user_message(prompt)
        history.add_ai_message(answer_text)

        stats["out_tokens"] = total_out_tokens or max(len(answer_text) // 4, 1)
        stats["in_tokens"] = total_in_tokens if has_in_tokens else None
        stats["elapsed"] = max(time.perf_counter() - start, 0.001)
        if queries:
            stats["queries"] = queries