"""Public API shapes (assignment §4.4) and the internal shape the model must return."""

from pydantic import BaseModel, Field, PrivateAttr, field_validator


class PlanRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=4000)
    max_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("scenario")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("scenario must contain at least 10 non-whitespace characters")
        return cleaned


class Citation(BaseModel):
    document: str
    page: int
    quote: str


class PlanStep(BaseModel):
    step: str
    why: str
    citations: list[Citation]
    # Who must act, as the draft stated it; used by the support check, never part of the answer.
    _applies_to: str = PrivateAttr(default="")


class NotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[Citation]
    _applies_to: str = PrivateAttr(default="")


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str


class ModelUse(BaseModel):
    step: str
    model: str


class Usage(BaseModel):
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    models: list[ModelUse] = []


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    usage: Usage


# ---- saved answers shown in the web UI ---------------------------------------------------------
class HistorySave(BaseModel):
    scenario: str = Field(min_length=1, max_length=4000)
    response: PlanResponse
    cached: bool = False


class HistoryItem(BaseModel):
    id: str
    scenario: str
    created_at: str  # ISO 8601, UTC


class HistoryEntry(HistoryItem):
    response: PlanResponse
    cached: bool = False


# ---- what the model returns (cites source labels, not documents/pages) -------------------------
class DraftCitation(BaseModel):
    source: str  # e.g. "S3"
    quote: str


class DraftStep(BaseModel):
    step: str
    why: str
    applies_to: str = ""  # who must act, and under what condition
    citations: list[DraftCitation] = []


class DraftNotAllowed(BaseModel):
    what: str
    alternative: str
    applies_to: str = ""
    citations: list[DraftCitation] = []


class DraftPlan(BaseModel):
    plan: list[DraftStep] = []
    not_allowed: list[DraftNotAllowed] = []
    open_questions: list[OpenQuestion] = []


class Decomposition(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=8)
