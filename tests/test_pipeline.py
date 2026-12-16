"""The pipeline's retry behaviour, with the model call replaced: no network, no key, no waiting."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import APIConnectionError
from pydantic import ValidationError

from src.pipeline import pipeline
from src.pipeline.models import Answer, Question
from src.pipeline.settings import Settings

ANSWER = Answer(question="What is RAG?", text="A stand-in answer.", cost_usd=0.00002, latency_s=0.5)


def connection_error(msg: str) -> APIConnectionError:
    """The error the OpenAI library raises when the network fails: one the pipeline retries."""
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return APIConnectionError(message=msg, request=request)


async def test_retry_succeeds_after_two_failures():
    # arrange: two failures, then an answer; the backoff waits are skipped
    flaky = AsyncMock(side_effect=[connection_error("1"), connection_error("2"), ANSWER])
    with patch.object(pipeline, "ask_llm", flaky), patch.object(pipeline.asyncio, "sleep", AsyncMock()), \
            patch.object(pipeline, "log", MagicMock()):              # keep logs/pipeline.log for real runs
        # act
        ans = await pipeline.ask_llm_with_retry(Question(text="What is RAG?"))
    # assert
    assert ans.retries == 2
    assert flaky.call_count == 3


async def test_retry_gives_up_after_three_tries():
    broken = AsyncMock(side_effect=connection_error("down"))
    with patch.object(pipeline, "ask_llm", broken), patch.object(pipeline.asyncio, "sleep", AsyncMock()), \
            patch.object(pipeline, "log", MagicMock()):
        with pytest.raises(APIConnectionError):
            await pipeline.ask_llm_with_retry(Question(text="What is RAG?"))
    assert broken.call_count == 3


# --- Week 4 --------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def quiet_log(monkeypatch):
    """The tests below run the real ask_llm against a stand-in client: keep its log lines out of logs/pipeline.log."""
    monkeypatch.setattr(pipeline, "log", MagicMock())

def tool_reply(arguments: dict, tokens_in: int = 100, tokens_out: int = 50):
    """The parts of an OpenAI tool-call response that ask_llm reads."""
    call = SimpleNamespace(function=SimpleNamespace(name="answer_question", arguments=json.dumps(arguments)))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))],
                           usage=SimpleNamespace(prompt_tokens=tokens_in, completion_tokens=tokens_out))


def fake_client(*replies):
    create = AsyncMock(side_effect=list(replies))
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), create


async def test_ask_llm_reads_the_tool_call():
    client, create = fake_client(tool_reply({"content": "RAG grounds answers.", "confidence": 0.8,
                                             "sources": ["handbook#2"]}))
    with patch.object(pipeline, "get_client", lambda: client):
        ans = await pipeline.ask_llm(Question(text="What is RAG?"))
    assert (ans.text, ans.confidence, ans.sources) == ("RAG grounds answers.", 0.8, ["handbook#2"])
    assert ans.cost_usd == pytest.approx((100 * 0.15 + 50 * 0.60) / 1_000_000)
    assert create.call_args.kwargs["tool_choice"]["function"]["name"] == "answer_question"


async def test_a_confidence_out_of_range_is_retried():
    client, create = fake_client(tool_reply({"content": "x", "confidence": 1.5, "sources": []}),
                                 tool_reply({"content": "x", "confidence": 0.5, "sources": []}))
    with patch.object(pipeline, "get_client", lambda: client), \
         patch.object(pipeline.asyncio, "sleep", AsyncMock()):
        ans = await pipeline.ask_llm_with_retry(Question(text="What is RAG?"))
    assert (ans.confidence, ans.retries, create.call_count) == (0.5, 1, 2)


def test_cost_uses_the_model_that_answered():
    assert pipeline.cost_usd(1_000, 500, "gpt-4o-mini") == pytest.approx(0.00045)
    assert pipeline.cost_usd(1_000, 500, "gpt-4o") == pytest.approx(0.0075)


def test_a_model_without_a_price_is_refused():
    with pytest.raises(ValidationError, match="no price"):
        Settings(model="gpt-unknown")

