from contextlib import asynccontextmanager
from contextvars import ContextVar
import logging
import math
import time
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from compliance_planner.config import load_settings
from compliance_planner.history import HistoryStore
from compliance_planner.llm import (
    LLMClient,
    LLMProviderError,
    LLMRateLimited,
    LLMRequestError,
    LLMResponseError,
    LLMTimeout,
)
from compliance_planner.llm.gateway import NoModelAvailable
from compliance_planner.pipeline import BudgetExceeded, ModelOutputError
from compliance_planner.schemas import HistoryEntry, HistoryItem, HistorySave, PlanRequest, PlanResponse
from compliance_planner.service import build_planner, effective_cap, log_cost_caps

log = logging.getLogger(__name__)
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_prev_factory = logging.getLogRecordFactory()
if not getattr(_prev_factory, "_with_request_id", False):

    def _record_factory(*args, **kwargs):
        record = _prev_factory(*args, **kwargs)
        record.request_id = request_id_var.get()
        return record

    _record_factory._with_request_id = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(_record_factory)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s",
        )
    settings = load_settings()
    async with LLMClient() as llm:
        app.state.settings = settings
        app.state.planner = build_planner(settings, llm)
        log_cost_caps(settings, app.state.planner)
        app.state.history = HistoryStore(settings.history_db_path)
        _mount_frontend(app, settings.frontend_dir)
        yield


def _mount_frontend(app: FastAPI, directory) -> None:
    """Serve the built web UI at /. Added last, so every API route above takes precedence."""
    if any(getattr(route, "name", None) == "frontend" for route in app.routes):
        return
    if (directory / "index.html").is_file():
        app.mount("/", StaticFiles(directory=directory, html=True), name="frontend")
    else:
        log.info("no web UI build at %s; serving the API only", directory)


app = FastAPI(title="Compliance Planner", version="0.1.0", lifespan=lifespan)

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


def _error(status: int, kind: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": kind, "message": message}}, headers=headers)


def _error_for(exc: Exception) -> JSONResponse:
    for cls, status, kind in _ERRORS:
        if isinstance(exc, cls):
            retry_after = getattr(exc, "retry_after", None)
            headers = {"Retry-After": str(max(1, math.ceil(retry_after)))} if status == 429 and retry_after else None
            return _error(status, kind, str(exc), headers)
    log.exception("unhandled error request_id=%s", request_id_var.get(), exc_info=exc)
    return _error(500, "internal_error", "internal server error")


@app.middleware("http")
async def _request_id_middleware(request: Request, call_next) -> Response:
    req_id = (request.headers.get("x-request-id") or "").strip()[:128] or uuid.uuid4().hex
    token = request_id_var.set(req_id)
    started = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            response = _error_for(exc)
        response.headers["X-Request-ID"] = req_id
        log.info(
            "%s %s status=%d latency_ms=%d request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            int((time.perf_counter() - started) * 1000),
            req_id,
        )
        return response
    finally:
        request_id_var.reset(token)


@app.exception_handler(RequestValidationError)
async def _validation_error(_req: Request, exc: RequestValidationError) -> JSONResponse:
    return _error(422, "invalid_request", str(exc.errors()))


@app.exception_handler(StarletteHTTPException)
async def _http_error(_req: Request, exc: StarletteHTTPException) -> JSONResponse:
    kind = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    return _error(exc.status_code, kind, str(exc.detail))


@app.exception_handler(Exception)
async def _any_error(_req: Request, exc: Exception) -> JSONResponse:
    return _error_for(exc)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/plan", response_model=PlanResponse)
async def plan(req: PlanRequest, request: Request, response: Response) -> PlanResponse:
    planner = request.app.state.planner
    cap = effective_cap(request.app.state.settings, req.max_cost_usd, lambda: planner.answer_cost_bound())
    result = await planner.run(req.scenario, cap)
    response.headers["X-Cache"] = "hit" if result.cached else "miss"
    if result.dropped:
        log.info("verification removed %d item(s) request_id=%s: %s", len(result.dropped), request_id_var.get(), result.dropped)
    return result.response


# ---- saved answers for the web UI (sync handlers: FastAPI runs them in its thread pool) --------
@app.get("/v1/history", response_model=list[HistoryItem])
def history_list(request: Request) -> list[HistoryItem]:
    return request.app.state.history.list()


@app.post("/v1/history", response_model=HistoryItem, status_code=201)
def history_save(body: HistorySave, request: Request) -> HistoryItem:
    return request.app.state.history.add(body.scenario, body.response, body.cached)


@app.get("/v1/history/{run_id}", response_model=HistoryEntry)
def history_get(run_id: str, request: Request) -> HistoryEntry:
    entry = request.app.state.history.get(run_id)
    if entry is None:
        raise StarletteHTTPException(status_code=404, detail="no saved answer with this id")
    return entry


@app.delete("/v1/history/{run_id}", status_code=204)
def history_delete(run_id: str, request: Request) -> Response:
    if not request.app.state.history.delete(run_id):
        raise StarletteHTTPException(status_code=404, detail="no saved answer with this id")
    return Response(status_code=204)
