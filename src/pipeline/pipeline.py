"""The capstone's batch pipeline (Week 2): Week 1's call, made async, retried, batched, logged and stored.
Week 4: the call returns a structured answer through a strict tool, any priced model can be used,
and stream_answer streams the answer from the model as it is written.

From a notebook in notebooks/:     run_id, summary = await run()
From a terminal at the repo root:  python -m src.pipeline.pipeline
"""
import asyncio
import csv
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import AsyncIterator

import numpy as np
from openai import APIConnectionError, AsyncOpenAI, InternalServerError, RateLimitError

from .logging_config import get_logger
from .models import Answer, Question, RunSummary
from .settings import PRICES, ROOT, Settings
from .store import connect, save_run

SETTINGS = Settings()
log = get_logger(log_path=SETTINGS.log_path)

# Failures that may not happen on the next try: the network (timeouts included), a rate limit, a server error,
# and (Week 4) a reply that breaks the answer's rules, such as a confidence of 1.5: Pydantic's ValidationError
# is a ValueError, and the next reply may keep the rules. Anything else, such as a missing key, isn't retried.
RETRYABLE = (APIConnectionError, RateLimitError, InternalServerError, ValueError)

# The shape every answer must have. strict=True makes the model's arguments match it exactly.
ANSWER_TOOL = {
    "type": "function",
    "function": {
        "name": "answer_question",
        "description": "Answer the user's question.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The answer, in 2-4 sentences."},
                "confidence": {"type": "number", "description": "How sure you are, from 0.0 to 1.0."},
                "sources": {"type": "array", "items": {"type": "string"},
                            "description": "Where the answer comes from; an empty list for general knowledge."},
            },
            "required": ["content", "confidence", "sources"],
            "additionalProperties": False,
        },
    },
}


@lru_cache(maxsize=1)
def get_client() -> AsyncOpenAI:
    """One client for the whole run, created on first use (it reads OPENAI_API_KEY then).
    max_retries=0: the SDK would otherwise retry on its own, unlogged. Here every retry is ours, and logged.
    Week 4: each attempt gives up after 30 seconds without a reply."""
    return AsyncOpenAI(timeout=30.0, max_retries=0)


def cost_usd(tokens_in: int, tokens_out: int, model: str | None = None) -> float:
    """Week 1's formula, with the prices of the model that answered."""
    price_in, price_out = PRICES[model or SETTINGS.model]
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def messages_for(text: str) -> list[dict]:
    return [{"role": "system", "content": SETTINGS.system_prompt}, {"role": "user", "content": text}]


async def ask_llm(q: Question, model: str | None = None) -> Answer:
    """One call that must answer through ANSWER_TOOL; the arguments are checked by Pydantic."""
    model = model or SETTINGS.model
    if model not in PRICES:                             # checked before the call, so nothing is paid for
        raise KeyError(f"no price for {model!r}: add it to PRICES first")
    t0 = time.perf_counter()
    resp = await get_client().chat.completions.create(
        model=model,
        temperature=SETTINGS.temperature,
        messages=messages_for(q.text),
        tools=[ANSWER_TOOL],
        tool_choice={"type": "function", "function": {"name": "answer_question"}},
        parallel_tool_calls=False,
    )
    calls = resp.choices[0].message.tool_calls
    if not calls:
        raise ValueError("the model did not call answer_question")
    args = json.loads(calls[0].function.arguments)
    ans = Answer(
        question=q.text,
        text=args["content"],
        confidence=args["confidence"],
        sources=args["sources"],
        cost_usd=cost_usd(resp.usage.prompt_tokens, resp.usage.completion_tokens, model),
        latency_s=time.perf_counter() - t0,
    )
    log.info(f"asked {model}: {q.text[:40]} ({ans.latency_s:.2f}s, ${ans.cost_usd:.6f})")
    return ans


async def ask_llm_with_retry(q: Question, tries: int | None = None, model: str | None = None) -> Answer:
    """Up to `tries` attempts (default: the settings' max_tries), waiting 1 s, then 2 s, ... between them.
    Only RETRYABLE errors are retried; every error is logged and re-raised, so a failure is never silent.
    The answer's latency_s is what the user waited: every attempt and every pause."""
    tries = tries or SETTINGS.max_tries
    t0 = time.perf_counter()
    for attempt in range(tries):
        try:
            ans = await ask_llm(q, model=model)
        except RETRYABLE as exc:
            if attempt == tries - 1:
                log.error(f"gave up after {tries} tries: {q.text[:40]} ({exc!r})")
                raise
            log.warning(f"retry {attempt + 1} for: {q.text[:40]} ({exc!r})")
            await asyncio.sleep(2 ** attempt)
        except Exception as exc:
            log.error(f"not retried: {q.text[:40]} ({exc!r})")
            raise
        else:
            ans.retries = attempt
            ans.latency_s = time.perf_counter() - t0
            return ans
    raise RuntimeError("unreachable")


async def stream_answer(q: Question, model: str | None = None) -> AsyncIterator[str]:
    """Yield the answer's text as the model writes it: one small piece (a delta) at a time."""
    stream = await get_client().chat.completions.create(
        model=model or SETTINGS.model,
        temperature=SETTINGS.temperature,
        messages=messages_for(q.text),
        stream=True,
    )
    sent = False
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            sent = True
            yield chunk.choices[0].delta.content
    if not sent:                                        # no text at all: a failed call
        raise ValueError("the model's stream ended without any text")


async def open_stream(q: Question, tries: int | None = None, model: str | None = None
                      ) -> tuple[str, AsyncIterator[str]]:
    """Start stream_answer and wait for its first piece, retried like ask_llm.
    Returns the first piece and the rest of the stream, so an error is raised before anything is sent."""
    tries = tries or SETTINGS.max_tries
    for attempt in range(tries):
        stream = stream_answer(q, model=model)
        try:
            return await anext(stream), stream
        except RETRYABLE as exc:
            await stream.aclose()
            if attempt == tries - 1:
                log.error(f"stream gave up after {tries} tries: {q.text[:40]} ({exc!r})")
                raise
            log.warning(f"stream retry {attempt + 1} for: {q.text[:40]} ({exc!r})")
            await asyncio.sleep(2 ** attempt)
        except Exception as exc:
            await stream.aclose()
            log.error(f"stream not retried: {q.text[:40]} ({exc!r})")
            raise
    raise RuntimeError("unreachable")


async def run_in_batches(questions: list[Question], batch_size: int | None = None, model: str | None = None
                         ) -> tuple[list[Answer], list[Question]]:
    """Each batch runs in parallel; a question that fails every try is kept aside, not fatal."""
    batch_size = batch_size or SETTINGS.batch_size
    answers: list[Answer] = []
    failed: list[Question] = []
    for i in range(0, len(questions), batch_size):
        chunk = questions[i : i + batch_size]
        log.info(f"batch {i // batch_size + 1}: {len(chunk)} questions")
        results = await asyncio.gather(*(ask_llm_with_retry(q, model=model) for q in chunk),
                                       return_exceptions=True)
        for q, r in zip(chunk, results):
            if isinstance(r, BaseException):
                failed.append(q)
            else:
                answers.append(r)
        await asyncio.sleep(0.1)                        # a short pause between batches
    return answers, failed


def load_questions(path: Path | None = None) -> list[Question]:
    """Read a CSV with a `text` column (default: data/questions.csv); blank rows are skipped.
    utf-8-sig also reads the invisible mark Excel puts at the start of a "CSV UTF-8" file."""
    path = path or SETTINGS.questions_csv
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if "text" not in (reader.fieldnames or []):
            raise ValueError(f"{path} needs a 'text' column; its header is {reader.fieldnames}")
        return [Question(text=row["text"].strip()) for row in reader if (row.get("text") or "").strip()]


def summarise_run(answers: list[Answer], n_questions: int, started_at: float, elapsed_s: float,
                  model: str | None = None) -> RunSummary:
    """Roll the answers up into one row, with the two KPIs measured the way Week 1 did."""
    latencies = [a.latency_s for a in answers]
    return RunSummary(
        started_at=started_at,
        elapsed_s=elapsed_s,
        model=model or SETTINGS.model,
        n_questions=n_questions,
        n_failed=n_questions - len(answers),
        n_retries_total=sum(a.retries for a in answers),
        total_cost_usd=sum(a.cost_usd for a in answers),
        cost_per_query=float(np.mean([a.cost_usd for a in answers])) if answers else 0.0,
        latency_p50_s=float(np.percentile(latencies, 50)) if answers else 0.0,
        latency_p95_s=float(np.percentile(latencies, 95)) if answers else 0.0,
    )


def save_answer(ans: Answer, label: str = "api", model: str | None = None) -> int:
    """Store one answer as a one-question run (Week 4: the API saves every /ask_batched answer)."""
    summary = summarise_run([ans], 1, time.time() - ans.latency_s, ans.latency_s, model)
    con = connect(SETTINGS.db_path)
    try:
        return save_run(con, summary, [ans], label=label)
    finally:
        con.close()


async def run(questions: list[Question] | None = None, model: str | None = None,
              label: str = "batch") -> tuple[int, RunSummary]:
    """Load, answer, summarise, store. Returns the run's id in data/answers.db and its summary."""
    questions = load_questions() if questions is None else questions
    log.info(f"run start: {len(questions)} questions, model {model or SETTINGS.model}, label {label}")
    started_at, t0 = time.time(), time.perf_counter()
    answers, failed = await run_in_batches(questions, model=model)
    if questions and not answers:                        # nothing to measure: save no misleading row
        raise RuntimeError(f"all {len(questions)} questions failed, so no run was saved; "
                           f"the reason is in {SETTINGS.log_path.relative_to(ROOT)}")
    summary = summarise_run(answers, len(questions), started_at, time.perf_counter() - t0, model)
    con = connect(SETTINGS.db_path)
    try:
        run_id = save_run(con, summary, answers, label=label)
    finally:
        con.close()
    log.info(f"run {run_id} saved: {summary.model_dump_json()}")
    return run_id, summary


def main() -> None:
    run_id, s = asyncio.run(run())
    print(f"run {run_id}: {s.n_questions - s.n_failed}/{s.n_questions} answered, {s.n_failed} failed, "
          f"{s.n_retries_total} retries, {s.elapsed_s:.2f}s")
    print(f"cost/query ${s.cost_per_query:.6f} · latency p50 {s.latency_p50_s:.2f}s · p95 {s.latency_p95_s:.2f}s")
    print(f"saved to {SETTINGS.db_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()



