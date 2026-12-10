"""Typed response models matching the Compliance Planner API schema."""

from pydantic import BaseModel, Field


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
