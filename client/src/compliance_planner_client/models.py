"""Typed request and response models matching the Compliance Planner API schema."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PlanRequest(BaseModel):
    """Body of POST /v1/plan. Same limits as the server, so a bad request fails before it is sent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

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
    citations: list[Citation] = Field(default_factory=list)


class NotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[Citation] = Field(default_factory=list)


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
    models: list[ModelUse] = Field(default_factory=list)


class PlanResponse(BaseModel):
    plan: list[PlanStep] = Field(default_factory=list)
    not_allowed: list[NotAllowed] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    cached: bool | None = Field(default=None, exclude=True)


class HealthStatus(BaseModel):
    status: str
