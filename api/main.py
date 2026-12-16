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
