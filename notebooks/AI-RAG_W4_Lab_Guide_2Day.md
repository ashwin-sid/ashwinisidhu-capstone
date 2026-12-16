# Week 4 — Lab Guide (2-Day)

**LLM App Foundations + Model Landscape**
Phase 1 · Foundations, Eval Literacy & System Design

**Companion files:** deck `AI-RAG_W4_Deck_2Day.pptx` (53 slides) · notebooks `wk04_day1_tokens_and_structure.ipynb` and `wk04_day2_streaming_and_models.ipynb`

---

## What you'll be able to do by the end of this lab

1. Count a prompt's tokens before a call with `tiktoken`, and price any call from `response.usage` for the model that answered.
2. Get a structured answer from the model with a strict tool call, and check its rules with Pydantic.
3. Stream an answer from the model itself, with a time limit on every call and a retry that stops at the first piece.
4. Change a database's tables in place with a versioned migration that keeps every row.
5. Compare two models on your own questions, with the cost and latency of each, and record the choice.
6. Tell an additive change to the `Answer` from a breaking one, and write the rule into ADR 0002.

## How this week is organised

Every demo runs in a **Jupyter notebook — one per day**. Your capstone always calls the real model through your pipeline.

| When | In class | Your lab work | Time |
|---|---|---|---|
| **Day 1** (Sat) | Day 1 notebook §1–§5 on screen; a 25-minute sandbox to start Step 1 | — | — |
| **Saturday evening** | — | **Step 1** the pipeline: strict tool calls, prices, the migration (checked by Day 1 §6) | ~60 min |
| **Day 2** (Sun) | Day 2 notebook §1–§4; a 27-minute sandbox to start Step 2 | — | — |
| **Sunday evening** | — | **Step 2** the API (Day 2 §5a–§5b) · **Step 3** the comparison (Day 2 §5c) | ~50 + ~30 min |
| **By Wednesday** | — | **Step 4** two ADR sections · practice assignment (Day 2 §6) | ~20 + ~45 min |

About **2 h 40 min** of lab in total, plus the practice assignment.

**API spend:** under three cents. The tests and the practice check make no model calls. Steps 1 and 2 make a handful of real calls on `gpt-4o-mini`; Step 3 makes 20, ten of them on `gpt-4o`, for under two cents.

**If you must cut something,** this is the priority order: Step 1 → Step 2 → Step 3 → Step 4 → the practice assignment. Week 5 starts from your `/ask_batched` with six fields and 15 green tests.

---

## Prerequisites checklist

- [ ] Week 3 done: `src/api/main.py` with `/ask`, `/ask_batched` and `/health`; `pytest` says `7 passed`.
- [ ] `docs/adr/0001-capstone-framing.md` (Week 1) and `docs/adr/0002-api-contract.md` (Week 3) are in your repo.
- [ ] `data/answers.db` from Week 2 exists, with at least one run.
- [ ] Your `.venv` exists. Every terminal command this week runs from the repo root with it active: `source .venv/bin/activate`.

## Finding things in Vocareum

1. Open **Vocareum** from the course menu → open the lab in a new window → **Week 4**.
2. The **Files** tab holds the two notebooks: the only files this week.
3. Open a terminal with **File → New → Terminal**. On Sunday you'll want **two**: one runs the API, the other runs commands.
4. A service on port 8000 is opened through Vocareum's port link in your browser. In a terminal or a notebook on the same machine, `http://localhost:8000` works as written.

## Files for this week

| File | Put it in your repo at | Used in |
|---|---|---|
| `wk04_day1_tokens_and_structure.ipynb` | `notebooks/` | Day 1 demo · Step 1 check (§6) |
| `wk04_day2_streaming_and_models.ipynb` | `notebooks/` | Day 2 demo · Steps 2–3 (§5) · practice (§6) |

There is no helper module this week. Every file you write is printed in full in this guide.

---

## How to read this guide

Every sub-step follows the same seven-beat shape:

1. **What we're doing & why** — the goal, before any code.
2. **Where we are now** — what your repo looks like at the start.
3. **What we're about to change** — the plan, in words.
4. **Make the change** — the exact code and commands, with line-by-line notes where useful.
5. **Run it** — the literal command or cell.
6. **What you should see** — blocks marked *(example)* show typical output: model wording, times and costs will differ. Unmarked blocks are exact.
7. **What just happened** — what the output means and why it matters.

Where useful, a **Watch for** box lists the common ways the sub-step fails.

---

# Day 1 hands-on — the Day 1 notebook

Open `wk04_day1_tokens_and_structure.ipynb` and run it top to bottom. Each section matches a block of slides:

| § | Topic | Slides | You should finish the section knowing… |
|---|---|---|---|
| 0 | Setup | 2 | `openai`, `tiktoken` and `pydantic` import in your kernel |
| 1 | Tokens, counted before the call | 5, 8 | that a token is a piece of a word, and that the count depends on the language |
| 2 | Cost: estimate, then the truth from `usage` | 6 | the formula, and why `gpt-4o` costs 16.7× more than `gpt-4o-mini` |
| 3 | Approach 1: ask for JSON, then parse | 14, 15 | why a friendly sentence breaks `json.loads` |
| 4 | Approach 2: JSON mode | 16 | that JSON mode guarantees JSON, not **your** JSON |
| 5 | Approach 3: a strict tool call | 17, 18 | where the arguments are, and what `strict` adds; Pydantic still checks the rules |
| 6 | **Your capstone: check Lab Step 1** | 23 | — this checks **Lab Step 1**, tonight |

---

# Step 1 — The pipeline: strict tool calls, prices, a migration (~60 min · Saturday evening)

Tonight every change is in `src/pipeline/`. Your API and its tests stay exactly as Week 3 left them until tomorrow, so Week 3's seven tests keep passing all evening.

## 1a — `tiktoken`, and a green start · 5 min

**1. What we're doing & why.** `tiktoken` counts tokens the way OpenAI's models do; the Day 1 notebook and the practice assignment use it. Before changing anything, check that Week 3's tests pass, so any failure later tonight is from tonight's work.

**2. Where we are now.** Week 3's repo: `pytest` says `7 passed`.

**3. What we're about to change.** One line in `requirements.txt`.

**4. Make the change.** Replace `requirements.txt` with exactly this (Week 3's list, plus `tiktoken`):

```text
openai>=1.40
pydantic>=2.0
python-dotenv>=1.0
httpx>=0.27
numpy>=1.24
tiktoken>=0.7
fastapi>=0.110
uvicorn[standard]>=0.27
streamlit>=1.32
pytest>=8.0
pytest-asyncio>=0.24
```

Then, with `.venv` active:

```bash
pip install -r requirements.txt
```

**5. Run it.**

```bash
python -c "import tiktoken; print('OK · tiktoken', tiktoken.__version__, '·', len(tiktoken.encoding_for_model('gpt-4o-mini').encode('What is RAG?')), 'tokens')"
pytest -q
```

**6. What you should see** *(the version and the time may differ)*

```
OK · tiktoken 0.14.0 · 5 tokens
.......                                                                  [100%]
7 passed in 0.70s
```

**7. What just happened.** `tiktoken` counted `What is RAG?` as 5 tokens, the same count as Day 1 notebook §1. The first time, it downloads the encoding (a few MB) and keeps it, so later counts need no network. Week 3's tests pass: a green start.

**Watch for.**
- `ModuleNotFoundError: No module named 'tiktoken'` → `.venv` isn't active. Run `source .venv/bin/activate` and install again.

## 1b — `models.py`: `confidence` and `sources` · 5 min

**1. What we're doing & why.** The answer tool returns two more things than text: how sure the model is, and where the answer comes from. The pipeline's `Answer` needs fields for them.

**2. Where we are now.** Week 2's `src/pipeline/models.py`: `Question`, `Answer` and `RunSummary`.

**3. What we're about to change.** Two lines at the end of `Answer`. Both have defaults, so anything that builds an `Answer` without them, like Week 3's tests, still works.

**4. Make the change.** Replace `src/pipeline/models.py` with:

```python
"""The shapes that flow through the pipeline. Every one is validated when it is created."""
from pydantic import BaseModel, Field


class Question(BaseModel):
    text: str = Field(min_length=1)


class Answer(BaseModel):
    question: str
    text: str
    cost_usd: float = Field(ge=0.0)
    latency_s: float = Field(ge=0.0)
    retries: int = Field(default=0, ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)   # Week 4: from the answer tool
    sources: list[str] = Field(default_factory=list)                  # Week 4: from the answer tool


class RunSummary(BaseModel):
    started_at: float                       # Unix time when the run began
    elapsed_s: float = Field(ge=0.0)
    model: str
    n_questions: int = Field(ge=0)
    n_failed: int = Field(ge=0)
    n_retries_total: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    cost_per_query: float = Field(ge=0.0)   # KPI: mean cost of the answered questions
    latency_p50_s: float = Field(ge=0.0)    # KPI: median seconds per answer
    latency_p95_s: float = Field(ge=0.0)    # KPI: the time 95% of answers beat
```

**Reading it line by line:**
- `confidence: float | None = Field(default=None, ge=0.0, le=1.0)` — a number from 0 to 1, or nothing. The range is checked here, by Pydantic: tonight you'll see why the API can't check it for you.
- `sources: list[str] = Field(default_factory=list)` — a new empty list for every `Answer` that doesn't set one.

**5–7.** It runs in 1f, with the rest of tonight's changes.

## 1c — `settings.py`: a price per model, and the prompt in a file · 8 min

**1. What we're doing & why.** Week 2 kept one model's prices in `Settings`. Tomorrow you'll run two models, and a cost computed with the wrong model's prices would be silently wrong. So the prices move into a table, one row per model, and `Settings` refuses a model that has no row. The system prompt can now come from a file, so a new prompt needs no code change.

**2. Where we are now.** `Settings` has `price_in_per_1m` and `price_out_per_1m`, and the system prompt is written in the class.

**3. What we're about to change.** Add `PRICES` and `default_system_prompt()`, remove the two price fields, and add a check on `model`.

**4. Make the change.** Replace `src/pipeline/settings.py` with:

```python
"""Runtime settings, validated when they are created. Paths are relative to the repo root,
so the pipeline finds its files from a notebook in notebooks/ or a terminal at the root."""
import os
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[2]          # src/pipeline/settings.py -> the repo root

# USD per 1M tokens (input, output): the OpenAI list prices when written. Check the pricing page.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def default_system_prompt() -> str:
    """The prompt in the file named by SYSTEM_PROMPT_FILE, if it is set; otherwise Week 1's."""
    path = os.environ.get("SYSTEM_PROMPT_FILE")
    return Path(path).read_text(encoding="utf-8").strip() if path else "You are concise."


class Settings(BaseModel):
    model: str = "gpt-4o-mini"
    system_prompt: str = Field(default_factory=default_system_prompt)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    batch_size: int = Field(default=5, gt=0, le=20)
    max_tries: int = Field(default=3, ge=1, le=5)
    questions_csv: Path = ROOT / "data" / "questions.csv"
    db_path: Path = ROOT / "data" / "answers.db"
    log_path: Path = ROOT / "logs" / "pipeline.log"

    @field_validator("model")
    @classmethod
    def model_has_a_price(cls, model: str) -> str:
        if model not in PRICES:
            raise ValueError(f"no price for {model!r}: add it to PRICES first")
        return model
```

**Reading it line by line:**
- `PRICES` — US dollars per million tokens, input and output, the list prices when written. Check the OpenAI pricing page; if a price has changed, change it here, in one place.
- `default_system_prompt()` — if the environment variable `SYSTEM_PROMPT_FILE` names a file, its text is the system prompt; otherwise Week 1's `"You are concise."`. Week 5 uses it to try new prompts.
- `Field(default_factory=default_system_prompt)` — the function runs each time a `Settings` is created, so the variable is read then, not when the file is imported.
- `@field_validator("model")` — runs whenever a `Settings` is created. `Settings(model="gpt-unknown")` raises a `ValidationError` that says `no price for 'gpt-unknown': add it to PRICES first`. A cost can never be priced with a missing price.

**5–7.** It runs in 1f.

## 1d — `store.py`: the migration · 10 min

**1. What we're doing & why.** `data/answers.db` needs new columns: a `label` for each run (so tomorrow's comparison runs can be told apart), and each answer's confidence, sources and `schema_version`. Deleting the file and starting again would lose every Week 2 run. A **migration** changes the tables in place, once, and keeps every row.

**2. Where we are now.** Week 2's `store.py`: `SCHEMA`, `connect()` and `save_run()`.

**3. What we're about to change.** Add `MIGRATIONS` and `migrate()`, call `migrate()` from `connect()`, and save the new values in `save_run()`.

**4. Make the change.** First, keep a copy of your database, in case anything goes wrong:

```bash
cp data/answers.db data/answers-week3-backup.db
```

Then replace `src/pipeline/store.py` with:

```python
"""The pipeline's store: one row per run, one row per answer, in data/answers.db.
Week 4: the tables are versioned with PRAGMA user_version and migrated in place, keeping every row."""
import json
import sqlite3
import time
from pathlib import Path

from .models import Answer, RunSummary

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at       REAL    NOT NULL,
    elapsed_s        REAL    NOT NULL,
    model            TEXT    NOT NULL,
    n_questions      INTEGER NOT NULL,
    n_failed         INTEGER NOT NULL,
    n_retries_total  INTEGER NOT NULL,
    total_cost_usd   REAL    NOT NULL,
    cost_per_query   REAL    NOT NULL,
    latency_p50_s    REAL    NOT NULL,
    latency_p95_s    REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS answers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    question    TEXT    NOT NULL,
    answer      TEXT    NOT NULL,
    cost_usd    REAL    NOT NULL,
    latency_s   REAL    NOT NULL,
    retries     INTEGER NOT NULL,
    created_at  REAL    NOT NULL
);
"""

# Each version's changes, applied once and in order. Week 2's tables (SCHEMA) are version 1.
MIGRATIONS = {
    2: [  # Week 4
        "ALTER TABLE runs ADD COLUMN label TEXT NOT NULL DEFAULT 'batch'",
        "ALTER TABLE answers ADD COLUMN confidence REAL",
        "ALTER TABLE answers ADD COLUMN sources TEXT NOT NULL DEFAULT '[]'",
        "ALTER TABLE answers ADD COLUMN schema_version TEXT NOT NULL DEFAULT 'v1'",
    ],
}


def migrate(con: sqlite3.Connection) -> int:
    """Bring the tables up to the newest version and return it. Safe to run any number of times,
    and from two connections at once."""
    for target in sorted(MIGRATIONS):
        if version_of(con) >= target:
            continue                                    # done already: no lock needed
        with con:                                       # all of a version's changes, or none
            con.execute("BEGIN IMMEDIATE")              # one writer at a time
            if version_of(con) >= target:
                continue                                # done by another connection
            for sql in MIGRATIONS[target]:
                con.execute(sql)
            con.execute(f"PRAGMA user_version = {target}")
    return version_of(con)


def version_of(con: sqlite3.Connection) -> int:
    """The version recorded in the file; Week 2's tables (0, never set) count as version 1."""
    return con.execute("PRAGMA user_version").fetchone()[0] or 1


def connect(path: Path) -> sqlite3.Connection:
    """Open the database (creating the file and both tables if needed), migrated to the newest version."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")              # an answer must belong to a run that exists
    con.executescript(SCHEMA)
    migrate(con)
    return con


def save_run(con: sqlite3.Connection, summary: RunSummary, answers: list[Answer], label: str = "batch") -> int:
    """Insert the run and its answers in one transaction. Returns the new run's id."""
    with con:                                           # commits at the end, or rolls back on an error
        cur = con.execute(
            "INSERT INTO runs (started_at, elapsed_s, model, n_questions, n_failed, n_retries_total,"
            " total_cost_usd, cost_per_query, latency_p50_s, latency_p95_s, label)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (summary.started_at, summary.elapsed_s, summary.model, summary.n_questions, summary.n_failed,
             summary.n_retries_total, summary.total_cost_usd, summary.cost_per_query,
             summary.latency_p50_s, summary.latency_p95_s, label))
        run_id = cur.lastrowid
        now = time.time()
        con.executemany(
            "INSERT INTO answers (run_id, question, answer, cost_usd, latency_s, retries, created_at,"
            " confidence, sources)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(run_id, a.question, a.text, a.cost_usd, a.latency_s, a.retries, now,
              a.confidence, json.dumps(a.sources)) for a in answers])
    return run_id
```

**Reading it line by line:**
- `SCHEMA` — Week 2's two tables, unchanged. A new database is created with them, then migrated like any other.
- `MIGRATIONS = {2: [...]}` — the changes that make version 2, in order. Week 2's tables count as version 1. A later week adds `3: [...]`; nobody edits version 2 once it has run.
- `ADD COLUMN ... NOT NULL DEFAULT 'batch'` — every existing run gets the label `batch`, which is what Week 2's runs were. Old answers get `sources` = `'[]'` and `schema_version` = `'v1'`; `confidence` stays empty, because Week 2's answers never had one.
- `version_of(con)` reads `PRAGMA user_version`, a number SQLite keeps inside the database file, 0 until something sets it. `or 1` reads a Week 2 database (0) as version 1.
- `if version_of(con) >= target: continue` — a database that is up to date is left alone, without taking any lock.
- `with con:` and `con.execute("BEGIN IMMEDIATE")` — each version's changes are committed together, or rolled back together if one fails. The `BEGIN` matters: Python's `sqlite3` opens a transaction by itself only before `INSERT`, `UPDATE` or `DELETE`, so without it every `ALTER TABLE` would be saved at once, and a failure halfway would leave some columns added and the version unchanged. The next run would then stop on a column that already exists. The version number is set inside the same transaction, so it can never say 2 while a column is missing.
- `IMMEDIATE` and the second `version_of` check — `IMMEDIATE` takes the write lock at once, so only one connection migrates at a time. Tomorrow the API and a notebook may open an old database at the same moment: the second one waits for the lock, reads the version again, finds 2, and does nothing.
- `connect()` turns on `PRAGMA foreign_keys` (as in Week 2) and calls `migrate()`: any code that opens the database sees version 2 before it reads or writes.
- `save_run(..., label="batch")` — writes the run's label, and each answer's `confidence` and `sources` (as a JSON string, because SQLite has no list type). `schema_version` takes its default, `'v1'`.

**5–7.** It runs in 1f and 1g.

## 1e — `pipeline.py`: strict tool calls · 15 min

**1. What we're doing & why.** `ask_llm` stops asking for text and makes the model answer through a tool, `answer_question`, whose arguments must match your schema exactly. You saw why on Day 1 (slides 17 and 18): asking for JSON in words is hope, JSON mode guarantees JSON, and a strict tool call guarantees **your** shape. Along the way the pipeline learns to use any model in `PRICES`, to give up on a call after 30 seconds, and to stream; the API uses the stream tomorrow.

**2. Where we are now.** Week 2's `src/pipeline/pipeline.py`.

**3. What we're about to change.** The whole file. Every function you know is still here, with the same name; `ask_llm` reads a tool call, several functions take a `model`, and four things are new: `ANSWER_TOOL`, `messages_for`, `stream_answer` and `open_stream`, `save_answer`.

**4. Make the change.** Replace `src/pipeline/pipeline.py` with:

```python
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
```

**Reading it line by line:**
- `ANSWER_TOOL` — the tool's name, a description, and a JSON Schema for its arguments. `"strict": True` makes the model's arguments match the schema exactly. Strict mode has two rules of its own: every property is listed in `required`, and `additionalProperties` is `False`.
- `RETRYABLE` — Week 2's three kinds of failure that can pass, plus `ValueError`: this week a reply can break the answer's rules (a confidence of 1.5, no tool call, arguments that aren't JSON), and the next reply may keep them. Pydantic's `ValidationError` and `json.JSONDecodeError` are both `ValueError`s. A missing key or a missing price still isn't retried.
- `AsyncOpenAI(timeout=30.0, max_retries=0)` — each attempt gives up after 30 seconds without a reply, with an `APITimeoutError` that your retry treats like any network failure. `max_retries=0` keeps the OpenAI library from retrying on its own, as in Week 2, so the 30 seconds really is per attempt: the worst case is three attempts plus the 1 s and 2 s waits.
- `if model not in PRICES: raise KeyError(...)` — `Settings` checks the default model, but `run(..., model="...")` can name any model. Checking before the call means a model without a price is never called, so it's never paid for; a `KeyError` isn't retried.
- `cost_usd(tokens_in, tokens_out, model=None)` — Week 1's formula, with the prices of the model that answered, from `PRICES`.
- `tool_choice={"type": "function", "function": {"name": "answer_question"}}` — the model **must** call this tool. `parallel_tool_calls=False` — exactly one call, so `calls[0]` is the answer.
- `message.tool_calls` — where the answer is. `message.content` is `None` in a tool-call reply. If there are no tool calls, `ValueError` makes it a failed call, so it's retried.
- `json.loads(calls[0].function.arguments)` — the arguments arrive as a JSON **string**; `json.loads` makes a dict.
- `Answer(..., confidence=args["confidence"], ...)` — Pydantic checks the rules strict mode can't: a confidence of `1.5` is a number, so strict mode lets it through, and `le=1.0` refuses it. That `ValidationError` is a failed call like any other, so `ask_llm_with_retry` asks again.
- `stream_answer(q, model=None)` — a plain call with `stream=True` (no tool: tomorrow's `/ask` streams text). `async for chunk in stream` reads the pieces as the model writes them; `delta.content` holds each piece of text. The first chunk carries only the role, which is why the `if` skips empty pieces. If the stream ends without any text, `sent` is still `False` and a `ValueError` makes it a failed call, retried like any other.
- `open_stream(q)` — starts `stream_answer` and waits for the first piece, with `ask_llm_with_retry`'s rules: `RETRYABLE` errors are retried, anything else is logged and raised at once. It returns the first piece and the rest of the stream. Tomorrow's `/ask` uses it so that a failure is an error **before** anything is sent, never halfway through. `anext` and `aclose` are the async versions of `next` and `close`.
- `save_answer(ans, label="api")` — stores one answer as a one-question run. Week 2's `answers` table needs a `run_id`, and a run records the model and its cost per query, so tomorrow's API answers are saved this way.
- `run(questions=None, model=None, label="batch")` — Week 2's run, now with a model and a label. Tomorrow's comparison is two calls to it.

## 1f — The tests: 13 passed · 10 min

**1. What we're doing & why.** Check tonight's code without calling the model: that `ask_llm` reads a tool call, that a confidence out of range is retried, that each model is priced with its own prices, that a model without a price is refused, and that the migration keeps Week 2's rows.

**2. Where we are now.** Week 3's `tests/test_pipeline.py` (two retry tests) and `tests/test_api.py` (five).

**3. What we're about to change.** Add four tests to `tests/test_pipeline.py`, and create `tests/test_store.py` with two. `tests/test_api.py` doesn't change tonight.

**4. Make the change.** Replace `tests/test_pipeline.py` with (the first two tests are Week 3's, unchanged):

```python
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
```

Create `tests/test_store.py`:

```python
"""Week 4's migration on a Week 2 database: every row kept, safe to run twice."""
import sqlite3

from src.pipeline import store

WEEK2_ROW = (1, "What is RAG?", "RAG grounds answers.", 0.00002, 0.5, 0, 1.0)


def week2_database(path):
    con = sqlite3.connect(path)
    con.executescript(store.SCHEMA)                     # Week 2's tables, user_version 0
    con.execute("INSERT INTO runs VALUES (1, 1.0, 2.0, 'gpt-4o-mini', 1, 0, 0, 0.00002, 0.00002, 0.5, 0.5)")
    con.execute("INSERT INTO answers VALUES (1, ?, ?, ?, ?, ?, ?, ?)", WEEK2_ROW)
    con.commit()
    return con


def test_migration_keeps_week2_rows(tmp_path):
    con = week2_database(tmp_path / "answers.db")
    assert store.migrate(con) == 2
    assert con.execute("SELECT label FROM runs").fetchall() == [("batch",)]
    assert con.execute("SELECT run_id, question, answer, cost_usd, latency_s, retries, created_at,"
                       " confidence, sources, schema_version FROM answers").fetchall() == \
        [WEEK2_ROW + (None, "[]", "v1")]


def test_migration_twice_changes_nothing(tmp_path):
    con = week2_database(tmp_path / "answers.db")
    store.migrate(con)
    columns = con.execute("PRAGMA table_info(answers)").fetchall()
    assert store.migrate(con) == 2
    assert con.execute("PRAGMA table_info(answers)").fetchall() == columns
```

**Reading it line by line:**
- `connection_error(msg)` and Week 3's two tests — unchanged from Week 3. They raise an `APIConnectionError` because the retry only repeats errors that can pass.
- `quiet_log` — an `autouse` fixture (it runs before every test in the file) that swaps the pipeline's logger for a `MagicMock`. The Week 4 tests run the real `ask_llm` against a stand-in client, so without it their lines would land in your real `logs/pipeline.log`.
- `tool_reply(arguments, ...)` — builds only the parts of an OpenAI response that `ask_llm` reads: `choices[0].message.tool_calls[0].function.arguments` and `usage`. `SimpleNamespace` is an object whose attributes you set by name.
- `fake_client(*replies)` — a client whose `chat.completions.create` is an `AsyncMock` that returns the replies in order. `patch.object(pipeline, "get_client", lambda: client)` swaps the real client for it.
- `create.call_args.kwargs["tool_choice"]` — checks what `ask_llm` **sent**: the forced tool.
- `test_a_confidence_out_of_range_is_retried` — the first reply has a confidence of `1.5`, the second `0.5`. One retry, two calls, and the answer has `0.5`.
- `pytest.approx` — compares floats with a tolerance, because `0.1 + 0.2` is not exactly `0.3` in floating point.
- `week2_database(path)` — a Week 2 database in a temporary folder (`tmp_path`), with one run and one answer. `migrate` must return 2, label the run `batch`, and keep the answer with the three new values.
- `test_migration_twice_changes_nothing` — a migration that ran once must find nothing to do the second time.

**5. Run it.**

```bash
pytest
```

**6. What you should see** *(the versions and the time may differ)*

```
============================= test session starts ==============================
platform linux -- Python 3.10.20, pytest-9.2.0, pluggy-1.7.0
...
collected 13 items

tests/test_api.py .....                                                  [ 38%]
tests/test_pipeline.py ......                                            [ 84%]
tests/test_store.py ..                                                   [100%]

============================== 13 passed in 0.90s ==============================
```

**7. What just happened.** Week 3's seven tests still pass: your API calls `ask_llm_with_retry` and reads `text`, `cost_usd` and `retries`, which haven't changed. The six new tests check tonight's pipeline with no key, no network and no cost.

**Watch for.**
- `ImportError: cannot import name 'PRICES'` or `AttributeError: 'Settings' object has no attribute 'price_in_per_1m'` → `settings.py` or `pipeline.py` is still Week 2's. Both are replaced tonight.
- `NameError: name 'anext' is not defined` → your Python is older than 3.10. Check with `python --version`.
- `sqlite3.OperationalError: duplicate column name` → a column was added by hand before the migration ran. Restore `data/answers-week3-backup.db` over `data/answers.db` and run again.

## 1g — Check it from the notebook, migrate, commit · 7 min

**1. What we're doing & why.** Let Day 1 notebook §6 run your tests and make one real call through your `ask_llm`, then migrate your real database.

**2. Where we are now.** 13 tests pass. Your database is still at Week 2's version: nothing has opened it since 1d.

**3. What we're about to change.** Nothing in code.

**4. Make the change.** Copy both Week 4 notebooks into `notebooks/` (from the Files tab). Open the Day 1 notebook, run §0, set `RUN_CAPSTONE = True` in §6 and run §6. Then, in the terminal:

```bash
python -c "from src.pipeline.store import connect; con = connect('data/answers.db'); print('version', con.execute('PRAGMA user_version').fetchone()[0], '· runs', con.execute('SELECT COUNT(*) FROM runs').fetchone()[0])"
```

**5. Run it.** As above.

**6. What you should see.** §6a, exact apart from the time:

```
13 passed in …s
```

§6b *(example)*:

```
confidence 0.95 · sources [] · $0.000043 · retries 0
Retrieval-augmented generation (RAG) answers a question by first retrieving relevant documents and then generating from them.
```

The terminal *(the version is exact; the number of runs is yours)*:

```
version 2 · runs 3
```

**7. What just happened.** A real answer came back through the tool, with a confidence checked by Pydantic and a cost priced for the model that answered. It costs a little more than a plain call, because the tool's schema is sent with every request as input tokens. Then `connect()` migrated your database: version 2, every Week 2 run still there. Run the command again: it prints the same, because a migration that has run finds nothing to do.

**Watch for.**
- §6b raises `AuthenticationError` → the key isn't in this environment. Vocareum: open a new terminal and restart the kernel. Own machine: `OPENAI_API_KEY=sk-...` in `.env`.
- `400 ... Invalid schema for function 'answer_question'` → a property is missing from `required`, or `additionalProperties` isn't `False`. Strict mode needs both.

## 1h — Commit · 2 min

```bash
git add requirements.txt src/pipeline/ tests/
git commit -m "W4 Step 1: strict tool-call answers, prices per model, answers.db migration"
```

### ✅ Checkpoint 1

- [ ] `pytest` says `13 passed`.
- [ ] Day 1 notebook §6b prints a confidence.
- [ ] The migration command prints `version 2`, with your Week 2 runs still counted.

---

# Day 2 in class — the Day 2 notebook

Open `wk04_day2_streaming_and_models.ipynb` and run §0–§4 with us:

| § | Topic | Slides | You should finish the section knowing… |
|---|---|---|---|
| 0 | Setup | 27 | — |
| 1 | Streaming from the model, timed | 29–33 | that streaming shortens the time to the first piece, not the total |
| 2 | Timeouts: per call and per batch | 32 | how a time limit turns a hang into an error you can handle |
| 3 | The cost of one answer, on two models | 36, 39 | how to price the same answer on both models from `usage` |
| 4 | Schema versioning: is the new `Answer` still v1? | 44 | why three new fields are additive, and what would force a v2 |
| 5 | **Your capstone: the API, the migration, the comparison** | 46, 47 | — this is **Lab Steps 2–3**, tonight |
| 6 | Practice assignment | — | — take-home |

---

# Step 2 — The API: six fields, saved answers, a real stream (~50 min · Sunday evening)

## 2a — `main.py` · 15 min

**1. What we're doing & why.** Three changes behind the same three endpoints. `/ask_batched` returns the answer's confidence, sources and `schema_version`, and saves every answer to `data/answers.db`. `/ask` streams from the model, so the first words arrive while the rest is still being written. A model failure is still a clean 502, before any byte is sent.

**2. Where we are now.** Week 3's `src/api/main.py`: the public `Question` and `Answer` (three fields), `answer()`, and `/ask` streaming a finished answer word by word.

**3. What we're about to change.** The whole file. `answer()` and `words()` go; `model_failed()` is new. If you did Week 3's practice assignment, your `main.py` also has the `/metrics` middleware and endpoint: copy those two blocks into the new file, below `app = FastAPI(...)`, or they'll be gone. They don't change any test.

**4. Make the change.** Replace `src/api/main.py` with:

```python
"""The capstone's API: Week 2's pipeline behind a stable HTTP contract (ADR 0002).
Week 4: Answer gains three fields (an additive change: still v1), /ask streams from the model,
and every /ask_batched answer is saved to data/answers.db.

Run it from the repo root:   uvicorn src.api.main:app --port 8000
Try it in a browser:         http://localhost:8000/docs
"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.pipeline import pipeline
from src.pipeline.models import Question as PipelineQuestion


class Question(BaseModel):
    """What a caller sends. Public contract: ADR 0002."""
    question: str = Field(min_length=1)


class Answer(BaseModel):
    """What a caller gets back from /ask_batched. Public contract: ADR 0002."""
    content: str
    cost_usd: float
    retries: int
    confidence: float = Field(ge=0.0, le=1.0)       # Week 4
    sources: list[str]                              # Week 4
    schema_version: Literal["v1"] = "v1"            # Week 4


app = FastAPI(title="Capstone API", version="1.0.0")


@app.get("/health")
async def health():
    return {"status": "ok"}


def model_failed(exc: Exception) -> HTTPException:
    return HTTPException(status_code=502, detail=f"model call failed: {type(exc).__name__}")


@app.post("/ask_batched", response_model=Answer)
async def ask_batched(q: Question) -> Answer:
    """The whole answer as one JSON object, saved as a one-question run labelled 'api'."""
    try:
        a = await pipeline.ask_llm_with_retry(PipelineQuestion(text=q.question))
    except Exception as exc:
        raise model_failed(exc) from exc
    pipeline.save_answer(a)
    return Answer(content=a.text, cost_usd=a.cost_usd, retries=a.retries,
                  confidence=a.confidence, sources=a.sources)


@app.post("/ask")
async def ask(q: Question):
    """The answer as a text stream, straight from the model. Errors before the first piece are a 502."""
    try:
        first, rest = await pipeline.open_stream(PipelineQuestion(text=q.question))
    except Exception as exc:
        raise model_failed(exc) from exc

    async def pieces():
        yield first
        try:
            async for piece in rest:
                yield piece
        except Exception as exc:                    # the status is already sent: end the stream, log why
            pipeline.log.error(f"stream broke after it started: {exc!r}")

    return StreamingResponse(pieces(), media_type="text/plain")
```

**Reading it line by line:**
- `confidence`, `sources`, `schema_version` — three new response fields. Under ADR 0002 a new response field is **additive**: callers ignore fields they don't know, so the contract is still v1 (Day 2 notebook §4 checked this).
- `confidence: float = Field(ge=0.0, le=1.0)` — required here, though optional in the pipeline's `Answer`: every answer that reaches a caller came through the tool, so it has one.
- `schema_version: Literal["v1"] = "v1"` — the shape's version, on every answer. `Literal["v1"]` means the only value allowed is `"v1"`; a v2 would be a new model, not a new value here.
- `model_failed(exc)` — the 502 both endpoints raise, naming the error's type, as in Week 3.
- `pipeline.save_answer(a)` — each `/ask_batched` answer is saved as a one-question run labelled `api`. It's saved after the model call succeeds, so a failed call saves nothing.
- `first, rest = await pipeline.open_stream(...)` — waits for the first piece, with the retries. Until it arrives, nothing has been sent, so a failure here is still a 502.
- `pieces()` — sends the first piece, then the rest as they arrive. If the model fails after that, the status `200` has already been sent: the stream simply ends, and the error is logged. A retry now would send words the reader has already seen.

**5–7.** It runs in 2c and 2d.

## 2b — `tests/test_api.py` · 10 min

**1. What we're doing & why.** Week 3's contract test compares the whole JSON body exactly, so it must change when fields are added: that's the test doing its job. The new tests check that an answer is saved, that `/ask` passes on the model's pieces, and that a stream that can't start is a 502.

**2. Where we are now.** Week 3's five API tests.

**3. What we're about to change.** Replace the file: seven tests.

**4. Make the change.** Replace `tests/test_api.py` with:

```python
"""The public contract (ADR 0002), with the model call replaced: no network, no key."""
import json
import sqlite3
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError

from src.api.main import app
from src.pipeline import pipeline
from src.pipeline.models import Answer

client = TestClient(app)
ANSWER = Answer(question="What is RAG?", text="RAG grounds answers in documents.", cost_usd=0.00002,
                latency_s=0.5, confidence=0.9, sources=["handbook#2"])


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Every test saves into its own database and logs nowhere: never data/answers.db or logs/pipeline.log."""
    monkeypatch.setattr(pipeline.SETTINGS, "db_path", tmp_path / "answers.db")
    monkeypatch.setattr(pipeline, "log", MagicMock())
    return tmp_path / "answers.db"


def test_ask_batched_returns_the_contract():
    with patch.object(pipeline, "ask_llm", AsyncMock(return_value=ANSWER)):
        r = client.post("/ask_batched", json={"question": "What is RAG?"})
    assert r.status_code == 200
    # Week 4 added the last three fields: additive, so the contract is still v1 (ADR 0002).
    assert r.json() == {"content": "RAG grounds answers in documents.", "cost_usd": 0.00002, "retries": 0,
                        "confidence": 0.9, "sources": ["handbook#2"], "schema_version": "v1"}


def test_ask_batched_saves_an_api_run(temp_db):
    with patch.object(pipeline, "ask_llm", AsyncMock(return_value=ANSWER)):
        client.post("/ask_batched", json={"question": "What is RAG?"})
    con = sqlite3.connect(temp_db)
    run = con.execute("SELECT label, model, n_questions FROM runs").fetchall()
    row = con.execute("SELECT question, confidence, sources, schema_version FROM answers").fetchall()
    assert run == [("api", "gpt-4o-mini", 1)]
    assert row == [("What is RAG?", 0.9, json.dumps(["handbook#2"]), "v1")]


def test_ask_streams_the_model_pieces():
    async def pieces(q, model=None):
        for piece in ["RAG ", "grounds ", "answers."]:
            yield piece
    with patch.object(pipeline, "stream_answer", pieces):
        r = client.post("/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert r.text == "RAG grounds answers."


def test_ask_is_502_when_the_stream_cannot_start():
    async def broken(q, model=None):
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        raise APIConnectionError(message="down", request=request)
        yield                                           # makes this an async generator
    with patch.object(pipeline, "stream_answer", broken), patch.object(pipeline.asyncio, "sleep", AsyncMock()):
        r = client.post("/ask", json={"question": "What is RAG?"})
    assert r.status_code == 502
    assert r.json() == {"detail": "model call failed: APIConnectionError"}


def test_missing_question_is_422():
    r = client.post("/ask", json={})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "question"]


def test_empty_question_is_422():
    r = client.post("/ask_batched", json={"question": ""})
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "string_too_short"


def test_health_returns_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
```

**Reading it line by line:**
- `temp_db` with `autouse=True` — runs before **every** test in the file, pointing the pipeline's `db_path` at a new database in a temporary folder and swapping its logger for a `MagicMock`. Without it, the tests would add runs to your real `data/answers.db` and lines to `logs/pipeline.log`. `monkeypatch` puts both back after each test.
- `test_ask_batched_returns_the_contract` — the whole body, now six fields. The comment records why it's still v1.
- `test_ask_batched_saves_an_api_run` — reads the temporary database: one run labelled `api` with one question, and the answer with its confidence, sources and `schema_version`.
- `pieces(q, model=None)` — a stand-in for `stream_answer` that yields three pieces. `patch.object(pipeline, "stream_answer", pieces)` swaps it in where `open_stream` looks it up.
- `broken(...)` — raises an `APIConnectionError` before its first piece. The `yield` after the `raise` never runs; it's there because a function with a `yield` is a generator. `/ask` must answer 502 after three tries, with the backoff waits patched away.

## 2c — Run the tests · 5 min

**1. What we're doing & why.** See all 15 pass.

**2. Where we are now.** The new `main.py` and `test_api.py`.

**3. What we're about to change.** Nothing.

**4. Make the change.** —

**5. Run it.**

```bash
pytest
```

**6. What you should see** *(the versions and the time may differ)*

```
============================= test session starts ==============================
platform linux -- Python 3.10.20, pytest-9.2.0, pluggy-1.7.0
...
collected 15 items

tests/test_api.py .......                                                [ 46%]
tests/test_pipeline.py ......                                            [ 86%]
tests/test_store.py ..                                                   [100%]

============================== 15 passed in 0.60s ==============================
```

**7. What just happened.** Seven API tests, six pipeline tests, two store tests: no key, no network, under a second.

**Watch for.**
- `test_ask_batched_saves_an_api_run` fails with `sqlite3.OperationalError: no such table: runs` → nothing was saved, so the temporary database was never created: `pipeline.save_answer(a)` is missing from `ask_batched`.
- New rows in your real `data/answers.db` after `pytest` → the `temp_db` fixture is missing or misspelt.
- `test_ask_streams_the_model_pieces` fails with `assert 502 == 200` → `/ask` is still Week 3's, which calls `ask_llm`, not `stream_answer`: replace the whole file (2a).

## 2d — Run it, and check it from the notebook · 15 min

**1. What we're doing & why.** Call your service the way a client would, then let Day 2 notebook §5a–§5b check it.

**2. Where we are now.** 15 tests pass.

**3. What we're about to change.** Nothing in code.

**4. Make the change.** In terminal 1, at the repo root with `.venv` active:

```bash
uvicorn src.api.main:app --port 8000
```

In terminal 2:

```bash
curl -X POST http://localhost:8000/ask_batched -H "Content-Type: application/json" \
     -d '{"question": "What is RAG in one sentence?"}'
curl -N -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Explain async in five sentences."}'
```

**5. Run it.** As above. Then in the Day 2 notebook run §0, set `RUN_CAPSTONE = True` in §5, and run **§5a** and **§5b** (leave 5c for Step 3).

**6. What you should see.** The two curls *(example)*:

```
{"content":"RAG (retrieval-augmented generation) answers a question by first retrieving relevant passages and then generating the answer from them.","cost_usd":4.3e-05,"retries":0,"confidence":0.95,"sources":[],"schema_version":"v1"}
Async lets a program start a task and keep working while it waits for it to finish. ...
```

With `curl -N`, the second answer starts within a second and grows as the model writes it. §5a, the first three lines exact (the last line counts your own runs):

```
version : 2
runs    : label added · 12 columns
answers : confidence, sources, schema_version added · 11 columns
runs by label: {'api': 1, 'batch': 3}
```

§5b's first cell, exact:

```
200 ['confidence', 'content', 'cost_usd', 'retries', 'schema_version', 'sources']
last run: ('api', 'gpt-4o-mini', 1)
```

and its second cell *(example)*:

```
status 200 · first piece after 0.52 s · all of it after 1.63 s
Async lets a program start a task and keep working while it waits. ...
```

**7. What just happened.** `/ask_batched` returned six fields and saved its answer as an `api` run; `/ask` sent the first piece long before the last. Compare with Week 3, where the first word waited for the whole answer.

**Watch for.**
- §5 raises `ConnectError` → uvicorn isn't running in terminal 1.
- A `502` → the model call failed. `logs/pipeline.log` says how: `gave up after 3 tries` for the network or a rate limit, with every retry a line; `not retried` for anything that can't pass, usually the key.
- A stream that stops partway → look for `stream broke after it started` in `logs/pipeline.log`: the model failed after the first piece.

## 2e — Commit · 5 min

```bash
git add src/api/main.py tests/test_api.py
git commit -m "W4 Step 2: six-field Answer (still v1), saved API answers, /ask streams from the model"
```

### ✅ Checkpoint 2

- [ ] `pytest` says `15 passed`.
- [ ] §5b's first cell prints exactly the block in 2d.
- [ ] `curl -N` to `/ask` shows the answer growing.

---

# Step 3 — Two models, your questions (~30 min · Sunday evening)

## 3a — Two labelled runs · 10 min

**1. What we're doing & why.** `gpt-4o` costs 16.7× more than `gpt-4o-mini`. Whether it's worth it is a question about **your** questions, and a leaderboard can't answer it. Run the same ten questions through both, with the same code.

**2. Where we are now.** The service works; your database is at version 2.

**3. What we're about to change.** Nothing in code: Week 2's `run()`, with a model and a label.

**4. Make the change.** In Day 2 notebook §5c, run the first cell. (The service doesn't need to be running for §5c: it calls your pipeline directly.)

**6. What you should see** *(example)*

```
gpt-4o-mini  run 7: 10/10 answered · cost/query $0.000052 · total $0.000521 · p50 1.62 s · p95 2.40 s
gpt-4o       run 8: 10/10 answered · cost/query $0.000835 · total $0.008350 · p50 2.05 s · p95 3.11 s
```

**7. What just happened.** Two runs labelled `compare`, one per model, with cost per query and p50/p95 computed exactly as in Week 1. If either run shows fewer than 10/10 answered, run the cell again before you compare.

## 3b — Read the answers side by side · 10 min

**4. Make the change.** Run §5c's second cell. It prints each question with both models' confidence and the start of each answer *(example, first question)*:

```
Q1 What is retrieval-augmented generation in one sentence?
    mini  0.95  Retrieval-augmented generation (RAG) is a technique that combines retrieval of relevant documents...
    4o    0.95  Retrieval-augmented generation (RAG) is an AI approach that retrieves relevant information...
```

Read all ten. For each, ask: does `gpt-4o` say something `gpt-4o-mini` misses, or get right something it gets wrong? Or can't you tell? Note the question numbers.

## 3c — `docs/wk4-model-comparison.md` · 10 min

**4. Make the change.** Run §5c's last cell. It writes `docs/wk4-model-comparison.md` with the two runs' numbers in a table, **only if the file doesn't exist**, so running it again never overwrites your writing.

**6. What you should see** (exact, the first time)

```
wrote ../docs/wk4-model-comparison.md
3 sections left to write (Lab Step 3)
```

Open the file and replace each `<...>` placeholder:

1. **Where the bigger model was better** — two or three sentences, naming the questions (Q1–Q10) and what was better.
2. **Where I couldn't tell the difference** — two or three sentences.
3. **My choice and why** — one sentence: the model you choose, and the evidence. It goes into ADR 0001 in Step 4.

Check none are left, then commit:

```bash
grep -c "<" docs/wk4-model-comparison.md
git add docs/wk4-model-comparison.md
git commit -m "W4 Step 3: gpt-4o-mini vs gpt-4o on my questions"
```

**What you should see:** `0` from `grep`.

### ✅ Checkpoint 3

`docs/wk4-model-comparison.md` has both runs in its table and three sections in your words.

---

# Step 4 — Two ADR sections (~20 min · by Wednesday)

## 4a — ADR 0002: the `schema_version` section · 8 min

**1. What we're doing & why.** ADR 0002 says what callers may rely on. Now that every answer carries a `schema_version`, it needs the rule for when that version changes. This is the section on slide 45.

**4. Make the change.** Append this section to the end of `docs/adr/0002-api-contract.md`, exactly as written:

```markdown
## Schema versioning

- Every Answer carries a `schema_version` field.
- Today's shape is v1. Additive changes (new response fields, new endpoints, a different model) ship without a bump.
- Breaking changes (removed fields, renamed fields, type changes) ship as a new `schema_version` (v2, v3, …) and run in parallel with the previous version for at least two weeks.
- Consumers can request a specific version via a header or query parameter; default is the oldest still-supported version.
- The model and the cost budget go in ADR 0001, with the comparison as evidence.
- Week 4 added `confidence`, `sources` and `schema_version` to the Answer: additive, so still v1.
- Since Week 4, `/ask` streams from the model. A failure before the first piece is still a 502. A failure after it ends the stream early, with status 200 and no error in the body, and the error is logged. Week 3's `/ask` never sent half an answer; this is recorded here as a change to `/ask`'s behaviour. A caller who needs the whole answer, or a clear error, uses `/ask_batched`.
```

**7. What just happened.** The rule your tests and Day 2 notebook §4 already follow is now written down where a caller would look for it.

## 4b — ADR 0001: the model and the cost budget · 10 min

**1. What we're doing & why.** Which model your capstone uses, and what an answer may cost, are decisions with evidence behind them: tonight's comparison. ADR 0001 is where your capstone's decisions live.

**4. Make the change.** Append this section to the end of `docs/adr/0001-capstone-framing.md`, then replace each `<...>`:

```markdown
## Week 4: model and cost budget

- **Model:** <gpt-4o-mini or gpt-4o>
- **Evidence:** `docs/wk4-model-comparison.md`: <one sentence on what the ten answers showed>
- **Cost per query:** <the cost/query of your chosen model, from the comparison's table>
- **Cost budget:** <the most you'll accept per query, and per month at the volume you expect>
- **Revisit when:** <what would make you run the comparison again: a new model, a price change, a quality complaint>
```

For the monthly figure, multiply: *(example)* $0.000052 a query × 10,000 queries a month = $0.52 a month.

## 4c — Check and commit · 2 min

```bash
grep -c "<" docs/adr/0001-capstone-framing.md
git add docs/adr/
git commit -m "W4 Step 4: schema_version rule (ADR 0002), model and cost budget (ADR 0001)"
```

**What you should see:** `0` from `grep`.

### ✅ Checkpoint 4

`grep "^## " docs/adr/0002-api-contract.md` ends with `## Schema versioning`; ADR 0001 ends with your filled `## Week 4: model and cost budget`.

---

## Submit

Paste your **repository URL** into the cohort tracker, or the output of `git log --oneline` if your repo is local-only.

## Definition of done

- [ ] `requirements.txt` as in 1a.
- [ ] `src/pipeline/models.py`, `settings.py`, `store.py` and `pipeline.py` as in Step 1; `data/answers.db` at version 2.
- [ ] Day 1 notebook §6a prints `13 passed` after Step 1.
- [ ] `src/api/main.py` and `tests/test_api.py` as in Step 2; `pytest` says `15 passed`.
- [ ] Day 2 notebook §5b's first cell matches 2d exactly.
- [ ] `docs/wk4-model-comparison.md` with both runs and three sections in your words.
- [ ] ADR 0002 ends with the `schema_version` section; ADR 0001 has the Week 4 section with no placeholders.
- [ ] Repo URL (or `git log --oneline`) in the tracker.

---

# Troubleshooting

| Symptom | Likely cause → fix |
|---|---|
| `ModuleNotFoundError: No module named 'tiktoken'` | `.venv` not active, or Step 1a's install not run |
| `ValidationError: ... no price for 'gpt-...'` | The model isn't in `PRICES` in `settings.py`: add its prices first |
| `not retried: ... KeyError("no price for 'gpt-...'")` in `logs/pipeline.log` | A model passed to `run(..., model=...)` has no row in `PRICES`. Nothing was called or paid for: add its prices first |
| `RuntimeError: all ... questions failed, so no run was saved` | Read the `not retried` or `gave up` lines in `logs/pipeline.log`: they carry the real error |
| `TypeError: the JSON object must be str, bytes or bytearray, not NoneType` in `ask_llm` | The answer was read from `message.content`. In a tool-call reply it's `None`: read `message.tool_calls[0].function.arguments` |
| `TypeError: string indices must be integers` | `arguments` used as a dict. It's a JSON string: `json.loads` it first |
| `400 ... Invalid schema for function 'answer_question'` | Strict mode needs every property in `required` and `"additionalProperties": False` |
| A confidence of 1.5 gets through | `le=1.0` is missing on `confidence` in `models.py` |
| `sqlite3.OperationalError: duplicate column name` | A column was added by hand. Restore `data/answers-week3-backup.db` and run the migration again |
| `NameError: name 'anext' is not defined` | Python older than 3.10 |
| Tests add rows to `data/answers.db` | The `temp_db` fixture is missing from `tests/test_api.py` |
| `/ask` still sends a word every 50 ms | Week 3's `main.py`: replace the whole file (2a) |
| `502 {"detail":"model call failed: AuthenticationError"}` | The key isn't in this environment. Vocareum: open a new terminal. Own machine: `.env` |
| A stream stops partway | `stream broke after it started` in `logs/pipeline.log`: the model failed after the first piece |
| The notebook runs your old code | Restart the kernel and run §0 again: Python imports a module once per kernel |

## Optional stretch goals

- Add a test for a stream that breaks after its first piece: `/ask` should answer `200` with the first piece only, and log the error.
- Put a different system prompt in a file and start uvicorn with `SYSTEM_PROMPT_FILE=prompts/v2.txt uvicorn src.api.main:app --port 8000`. Do the answers change? Is that a breaking change to the contract?

---

# Next — Week 5

**Week 5 — Prompting and Evaluation.** You'll build a golden set of questions with expected answers, judge your capstone's answers against it with a second model, and compare prompts through `SYSTEM_PROMPT_FILE`. Then Design Review #1: you defend your capstone's design, with this week's comparison and ADRs as evidence.
