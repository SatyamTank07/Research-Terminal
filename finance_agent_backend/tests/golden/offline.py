"""Offline fakes for golden snapshot runs.

Every boundary that leaves the process is replaced: chat models, embeddings, market quotes and the clock
that dates the valuation. The fakes patch library classes (langchain_openai, yfinance) rather than app
modules, so snapshots keep working while app code moves between files. Two things track app code:
- Decision models (the extraction confidence call) are unreachable: the call fails as the gateway would when down, so the
  tagged extraction runs with its confidence "not run" and no per-filing answers need to be canned.
- CLOCK_TARGETS: update it when a module that reads today's date moves.
- CANNED_REPLIES: chat models answer "{}" except the judgements listed there (the Auditor's judgement and summary, the
  Strategist's judgement, the Risk Analyst's inventory and its coverage repair, the Forecaster's drivers and their
  rationale), which get the canned reply for their (ticker, year), the Report Answerer's answer and the general finance answer, all found by the
  opening line of their prompt. If such a line changes, that call gets "{}" again and the golden diff shows it (moat
  falling back to "not_assessed", no verified risks).
"""

import contextlib
import hashlib
import json
import random
import re
from datetime import date
from typing import Any, AsyncIterator, Dict, Iterator, List, Mapping, Optional
from unittest.mock import patch

import httpx
import openai
import pandas as pd
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai.resources.decisions import AsyncDecisions, Decisions

from tests.golden.answer_replies import ANSWER_REPLIES
from tests.golden.audit_replies import AUDIT_REPLIES, AUDIT_WRITE_REPLIES
from tests.golden.forecast_replies import FORECAST_REPLIES, FORECAST_WRITE_REPLIES
from tests.golden.risk_replies import RISK_REPAIR_REPLIES, RISK_REPLIES
from tests.golden.strategist_replies import STRATEGIST_REPLIES

GOLDEN_DATE = date(2026, 10, 28)
EMBEDDING_DIM = 1536
TREASURY_10Y_PCT = 4.3
CHAT_REPLY = "{}"
STRATEGIST_PROMPT = re.compile(r"Assess the business model and economic moat of (\w+) from its fiscal year (\d+) ")
RISK_PROMPT = re.compile(r"Build the risk inventory for (\w+) from its fiscal year (\d+) ")
RISK_REPAIR_PROMPT = re.compile(
    r"You are a Chief Risk Officer completing a risk inventory for (\w+) from its fiscal year (\d+) "
)
FORECAST_PROMPT = re.compile(r"Forecast (\w+) from its FY(\d+) 10-K: choose ")
FORECAST_WRITE_PROMPT = re.compile(r"Write the growth and margin rationale for the (\w+) FY(\d+) forecast\.")
AUDIT_PROMPT = re.compile(r"Audit the SEC 10-K financial statements for (\w+), fiscal year (\d+)\.")
AUDIT_WRITE_PROMPT = re.compile(r"Write the auditor summary for the (\w+) FY(\d+) audit ")
GENERAL_PROMPT = re.compile(r"Answer this general finance question ")
GENERAL_REPLY = "A DCF values a business as the present value of its future free cash flows."
ANSWER_PROMPT = re.compile(r"Answer the question about .+? \((\w+)\) from its FY(\d+) research report\.")
CANNED_REPLIES = (
    (ANSWER_PROMPT, ANSWER_REPLIES),
    (AUDIT_PROMPT, AUDIT_REPLIES),
    (AUDIT_WRITE_PROMPT, AUDIT_WRITE_REPLIES),
    (STRATEGIST_PROMPT, STRATEGIST_REPLIES),
    (RISK_PROMPT, RISK_REPLIES),
    (RISK_REPAIR_PROMPT, RISK_REPAIR_REPLIES),
    (FORECAST_PROMPT, FORECAST_REPLIES),
    (FORECAST_WRITE_PROMPT, FORECAST_WRITE_REPLIES),
)

MARKET: Dict[str, Dict[str, float]] = {
    "AAPL": {"last_price": 230.0, "market_cap": 3.45e12, "beta": 1.2},
    "AMZN": {"last_price": 220.0, "market_cap": 2.3e12, "beta": 1.3},
    "NVDA": {"last_price": 180.0, "market_cap": 4.4e12, "beta": 1.7},
    "TSLA": {"last_price": 250.0, "market_cap": 8.0e11, "beta": 2.0},
}

# Modules that read today's date: the valuation date (roll-forward) and the "is this year in the
# future?" checks on user-supplied years. Each module's `date` is replaced by FakeDate.
CLOCK_TARGETS = (
    "app.agents.pipeline.orchestrator.date",
    "app.agents.specialized.valuation_specialist.agent_valuation_specialist.date",
    "app.agents.specialized.supervisor.modules.valuation_parameters.calculate.date",
    "app.agents.specialized.supervisor.modules.filing_resolution.calculate.date",
)


class FakeDate(date):
    """`date` with a pinned today(), so the DCF roll-forward does not change from day to day."""

    @classmethod
    def today(cls) -> date:
        return GOLDEN_DATE


def chat_reply(messages: List[BaseMessage]) -> str:
    """The canned judgement whose prompt opens a message, for its (ticker, year), else "{}"."""
    for message in messages:
        if not isinstance(message.content, str):
            continue
        if GENERAL_PROMPT.match(message.content):
            return GENERAL_REPLY
        for prompt, replies in CANNED_REPLIES:
            found = prompt.match(message.content)
            if found:
                reply = replies.get((found.group(1), int(found.group(2))))
                return json.dumps(reply) if reply is not None else CHAT_REPLY
    return CHAT_REPLY


def _fake_generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=chat_reply(messages)))])


async def _fake_agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
    return _fake_generate(self, messages, stop, run_manager, **kwargs)


def _final_chunk(messages: List[BaseMessage]) -> ChatGenerationChunk:
    """The whole reply as one chunk that carries the finish signal a real OpenAI stream ends with."""
    return ChatGenerationChunk(message=AIMessageChunk(content=chat_reply(messages), response_metadata={"finish_reason": "stop"}))


def _fake_stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
    yield _final_chunk(messages)


async def _fake_astream(self, messages, stop=None, run_manager=None, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
    yield _final_chunk(messages)


def _unreachable_decisions(self, *args: Any, **kwargs: Any) -> Any:
    raise openai.APIConnectionError(message="decision gateway is offline in golden runs",
                                    request=httpx.Request("POST", "https://offline.invalid/v1/decisions"))


class FakeStructuredModel:
    """Stands in for `ChatOpenAI.with_structured_output(schema)`: returns the canned answer for that schema."""

    def __init__(self, schema: Any, responses: Mapping[str, Dict[str, Any]]):
        self.schema = schema
        self.responses = responses

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        canned = self.responses.get(self.schema.__name__)
        if canned is None:
            raise RuntimeError(f"No canned structured response for {self.schema.__name__}")
        return self.schema.model_validate(canned)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        return self.invoke(*args, **kwargs)


def fake_vector(text: str) -> List[float]:
    """Deterministic, non-zero pseudo-embedding (a zero vector makes cosine distance undefined)."""
    rng = random.Random(hashlib.sha256(text.encode("utf-8")).digest())
    return [rng.uniform(-1.0, 1.0) for _ in range(EMBEDDING_DIM)]


class _FastInfo:
    def __init__(self, quote: Dict[str, float]):
        self.last_price = quote["last_price"]
        self.market_cap = quote["market_cap"]


class FakeTicker:
    """yfinance.Ticker stand-in: fixed price, market cap and beta per ticker, fixed 10Y Treasury yield."""

    def __init__(self, symbol: str):
        self.symbol = symbol.strip().upper()

    @property
    def fast_info(self) -> Optional[_FastInfo]:
        quote = MARKET.get(self.symbol)
        return _FastInfo(quote) if quote else None

    @property
    def info(self) -> Dict[str, float]:
        quote = MARKET.get(self.symbol)
        return {"beta": quote["beta"]} if quote else {}

    def history(self, period: str = "5d") -> pd.DataFrame:
        if self.symbol == "^TNX":
            return pd.DataFrame({"Close": [TREASURY_10Y_PCT]})
        return pd.DataFrame({"Close": []})


@contextlib.contextmanager
def offline(structured_responses: Mapping[str, Dict[str, Any]]) -> Iterator[None]:
    """Runs the block with every external boundary faked; patches are removed on exit."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(ChatOpenAI, "_generate", _fake_generate))
        stack.enter_context(patch.object(ChatOpenAI, "_agenerate", _fake_agenerate))
        stack.enter_context(patch.object(ChatOpenAI, "_stream", _fake_stream))
        stack.enter_context(patch.object(ChatOpenAI, "_astream", _fake_astream))
        stack.enter_context(patch.object(
            ChatOpenAI, "with_structured_output",
            lambda self, schema, **kwargs: FakeStructuredModel(schema, structured_responses),
        ))
        stack.enter_context(patch.object(OpenAIEmbeddings, "embed_query", lambda self, text: fake_vector(text)))
        stack.enter_context(patch.object(
            OpenAIEmbeddings, "embed_documents",
            lambda self, texts, chunk_size=None, **kwargs: [fake_vector(text) for text in texts],
        ))
        stack.enter_context(patch.object(Decisions, "create", _unreachable_decisions))
        stack.enter_context(patch.object(AsyncDecisions, "create", _unreachable_decisions))
        stack.enter_context(patch("yfinance.Ticker", FakeTicker))
        for target in CLOCK_TARGETS:
            stack.enter_context(patch(target, FakeDate))
        yield
