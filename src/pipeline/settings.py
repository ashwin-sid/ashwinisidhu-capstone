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





