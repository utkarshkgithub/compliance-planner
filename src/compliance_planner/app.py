from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from compliance_planner.config import load_settings
from compliance_planner.llm import (
    LLMClient,
    LLMProviderError,
    LLMRateLimited,
    LLMRequestError,
    LLMResponseError,
    LLMTimeout,
)
from compliance_planner.pipeline import BudgetExceeded, ModelOutputError
from compliance_planner.schemas import PlanRequest, PlanResponse
from compliance_planner.llm.gateway import NoModelAvailable
from compliance_planner.service import build_planner, effective_cap

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    async with LLMClient() as llm:
        app.state.settings = settings
        app.state.planner = build_planner(settings, llm)
        yield


app = FastAPI(title="Compliance Planner", version="0.1.0", lifespan=lifespan)

# exception -> (HTTP status, error type)
_ERRORS: list[tuple[type[Exception], int, str]] = [
    (BudgetExceeded, 402, "budget_exceeded"),
    (NoModelAvailable, 503, "service_unavailable"),
    (LLMRateLimited, 429, "rate_limited"),
    (LLMTimeout, 504, "upstream_timeout"),
    (LLMProviderError, 502, "upstream_error"),
    (LLMResponseError, 502, "upstream_error"),
    (LLMRequestError, 502, "upstream_rejected"),
    (ModelOutputError, 502, "model_output_invalid"),
]


def _error(status: int, kind: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": kind, "message": message}})


@app.exception_handler(RequestValidationError)
async def _validation_error(_req: Request, exc: RequestValidationError) -> JSONResponse:
    return _error(422, "invalid_request", str(exc.errors()))


@app.exception_handler(Exception)
async def _any_error(_req: Request, exc: Exception) -> JSONResponse:
    for cls, status, kind in _ERRORS:
        if isinstance(exc, cls):
            return _error(status, kind, str(exc))
    log.exception("unhandled error")
    return _error(500, "internal_error", "internal server error")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/plan", response_model=PlanResponse)
async def plan(req: PlanRequest, request: Request, response: Response) -> PlanResponse:
    cap = effective_cap(request.app.state.settings, req.max_cost_usd)
    result = await request.app.state.planner.run(req.scenario, cap)
    response.headers["X-Cache"] = "hit" if result.cached else "miss"
    if result.dropped:
        log.info("verification removed %d item(s): %s", len(result.dropped), result.dropped)
    return result.response
