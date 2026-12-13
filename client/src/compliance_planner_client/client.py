"""Sync and async clients for the Compliance Planner REST API."""

import asyncio
import datetime
import email.utils
from collections.abc import Awaitable, Callable, Mapping
import math
import os
import random
import time
from typing import Self

import httpx
from pydantic import ValidationError

from compliance_planner_client.exceptions import (
    APIConnectionError,
    APITimeoutError,
    BudgetExceededError,
    CompliancePlannerError,
    InvalidRequestError,
    ModelOutputInvalidError,
    RateLimitedError,
    ResponseError,
    ServerError,
    ServiceUnavailableError,
    UpstreamError,
    UpstreamRejectedError,
    UpstreamTimeoutError,
)
from compliance_planner_client.models import HealthStatus, PlanRequest, PlanResponse

SERVER_REQUEST_TIMEOUT_S = 300.0  # the server's REQUEST_TIMEOUT_S when it is not set
POST_PROCESSING_MARGIN_S = 30.0  # the server's work after its last model call, plus sending the answer


def default_timeout_s() -> float:
    """How long a call waits by default: the server's request limit (REQUEST_TIMEOUT_S, read the way the server
    reads it) plus a margin, so an answer the server finishes at its limit, for example from a fallback model,
    still arrives."""
    raw = (os.getenv("REQUEST_TIMEOUT_S") or "").strip()
    try:
        server = float(raw) if raw else SERVER_REQUEST_TIMEOUT_S
    except ValueError as exc:
        raise ValueError(f"REQUEST_TIMEOUT_S must be a number, got {raw!r}") from exc
    if not math.isfinite(server) or server <= 0:
        raise ValueError(f"REQUEST_TIMEOUT_S must be a finite number > 0, got {raw!r}")
    return server + POST_PROCESSING_MARGIN_S

_BY_TYPE: dict[str, type[CompliancePlannerError]] = {
    "invalid_request": InvalidRequestError,
    "budget_exceeded": BudgetExceededError,
    "rate_limited": RateLimitedError,
    "service_unavailable": ServiceUnavailableError,
    "upstream_timeout": UpstreamTimeoutError,
    "upstream_error": UpstreamError,
    "upstream_rejected": UpstreamRejectedError,
    "model_output_invalid": ModelOutputInvalidError,
    "internal_error": ServerError,
}

_BY_STATUS: dict[int, type[CompliancePlannerError]] = {
    400: InvalidRequestError,
    402: BudgetExceededError,
    422: InvalidRequestError,
    429: RateLimitedError,
    500: ServerError,
    502: UpstreamError,
    503: ServiceUnavailableError,
    504: UpstreamTimeoutError,
}


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, (when - datetime.datetime.now(datetime.timezone.utc)).total_seconds())


def _error_from_response(resp: httpx.Response) -> CompliancePlannerError:
    error_type: str | None = None
    message: str | None = None
    try:
        err = resp.json().get("error")
        if isinstance(err, dict):
            error_type = err.get("type") if isinstance(err.get("type"), str) else None
            message = err.get("message") if isinstance(err.get("message"), str) else None
    except (ValueError, AttributeError):
        pass
    cls = _BY_TYPE.get(error_type or "") or _BY_STATUS.get(resp.status_code)
    if cls is None:
        cls = ServerError if resp.status_code >= 500 else CompliancePlannerError
    return cls(
        message or resp.text.strip()[:500] or f"HTTP {resp.status_code}",
        status_code=resp.status_code,
        error_type=error_type,
        retry_after=_retry_after(resp),
    )


def _parse_model[T: (HealthStatus, PlanResponse)](resp: httpx.Response, model: type[T]) -> T:
    try:
        obj = model.model_validate(resp.json())
    except (ValueError, ValidationError) as exc:
        raise ResponseError(f"Invalid response body: {exc}") from exc
    if isinstance(obj, PlanResponse):
        cache = (resp.headers.get("x-cache") or "").lower()
        if cache in ("hit", "miss"):
            return obj.model_copy(update={"cached": cache == "hit"})  # type: ignore[return-value]
    return obj


def _wrap_transport_error(exc: httpx.HTTPError, path: str, timeout: float) -> CompliancePlannerError:
    if isinstance(exc, httpx.TimeoutException):
        err: CompliancePlannerError = APITimeoutError(f"{path} timed out after {timeout}s")
    else:
        err = APIConnectionError(f"{path} connection failed: {exc}")
    err.__cause__ = exc
    return err


def _should_retry(method: str, err: CompliancePlannerError, max_delay_s: float) -> bool:
    if not err.retryable or (err.retry_after is not None and err.retry_after > max_delay_s):
        return False
    if method == "GET":
        return True
    if isinstance(err, (RateLimitedError, ServiceUnavailableError)):
        return True
    return isinstance(err.__cause__, (httpx.ConnectError, httpx.ConnectTimeout))


def _backoff(
    attempt: int, exc: CompliancePlannerError, base_s: float, max_s: float, jitter: Callable[[], float]
) -> float:
    if exc.retry_after is not None:
        return min(exc.retry_after, max_s)
    if base_s <= 0:
        return 0.0
    return min(base_s * (2**attempt) + jitter() * base_s, max_s)


def _plan_payload(request: PlanRequest | str, max_cost_usd: float | None) -> dict[str, object]:
    """The JSON body for POST /v1/plan. Accepts a `PlanRequest`, or a scenario string (with an optional
    `max_cost_usd`) that is turned into one, so both forms are validated the same way before sending."""
    if isinstance(request, PlanRequest):
        if max_cost_usd is not None:
            raise TypeError("pass max_cost_usd inside the PlanRequest, not as a separate argument")
    elif isinstance(request, str):
        try:
            request = PlanRequest(scenario=request, max_cost_usd=max_cost_usd)
        except ValidationError as exc:
            raise InvalidRequestError(f"Invalid plan request: {exc}") from exc
    else:
        raise TypeError(f"request must be a PlanRequest or a str, got {type(request).__name__}")
    return request.model_dump(mode="json", exclude_none=True)


class CompliancePlannerClient:
    """Synchronous client for the Compliance Planner REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float | None = None,
        max_retries: int = 2,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 30.0,
        headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._timeout = default_timeout_s() if timeout is None else timeout
        self._max_retries = max_retries
        self._base_delay = retry_base_delay_s
        self._max_delay = retry_max_delay_s
        self._sleep = sleep
        self._jitter = jitter
        self._http = httpx.Client(headers=headers, transport=transport, follow_redirects=True)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request(
        self, method: str, path: str, json: dict[str, object] | None = None, timeout: float | None = None
    ) -> httpx.Response:
        t = self._timeout if timeout is None else timeout
        url = f"{self._base_url}{path}"
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._http.request(method, url, json=json, timeout=t)
                if resp.status_code < 400:
                    return resp
                err = _error_from_response(resp)
            except httpx.HTTPError as exc:
                err = _wrap_transport_error(exc, path, t)
            if attempt >= self._max_retries or not _should_retry(method, err, self._max_delay):
                raise err
            if (delay := _backoff(attempt, err, self._base_delay, self._max_delay, self._jitter)) > 0:
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def health(self, *, timeout: float | None = None) -> HealthStatus:
        return _parse_model(self._request("GET", "/health", timeout=timeout), HealthStatus)

    def plan(
        self, request: PlanRequest | str, *, max_cost_usd: float | None = None, timeout: float | None = None
    ) -> PlanResponse:
        """Answer a scenario. Pass a `PlanRequest`, or a scenario string and an optional `max_cost_usd`."""
        return _parse_model(
            self._request("POST", "/v1/plan", json=_plan_payload(request, max_cost_usd), timeout=timeout),
            PlanResponse,
        )


class AsyncCompliancePlannerClient:
    """Asynchronous client for the Compliance Planner REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float | None = None,
        max_retries: int = 2,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 30.0,
        headers: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._timeout = default_timeout_s() if timeout is None else timeout
        self._max_retries = max_retries
        self._base_delay = retry_base_delay_s
        self._max_delay = retry_max_delay_s
        self._sleep = sleep
        self._jitter = jitter
        self._http = httpx.AsyncClient(headers=headers, transport=transport, follow_redirects=True)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def _request(
        self, method: str, path: str, json: dict[str, object] | None = None, timeout: float | None = None
    ) -> httpx.Response:
        t = self._timeout if timeout is None else timeout
        url = f"{self._base_url}{path}"
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._http.request(method, url, json=json, timeout=t)
                if resp.status_code < 400:
                    return resp
                err = _error_from_response(resp)
            except httpx.HTTPError as exc:
                err = _wrap_transport_error(exc, path, t)
            if attempt >= self._max_retries or not _should_retry(method, err, self._max_delay):
                raise err
            if (delay := _backoff(attempt, err, self._base_delay, self._max_delay, self._jitter)) > 0:
                await self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    async def health(self, *, timeout: float | None = None) -> HealthStatus:
        return _parse_model(await self._request("GET", "/health", timeout=timeout), HealthStatus)

    async def plan(
        self, request: PlanRequest | str, *, max_cost_usd: float | None = None, timeout: float | None = None
    ) -> PlanResponse:
        """Answer a scenario. Pass a `PlanRequest`, or a scenario string and an optional `max_cost_usd`."""
        return _parse_model(
            await self._request("POST", "/v1/plan", json=_plan_payload(request, max_cost_usd), timeout=timeout),
            PlanResponse,
        )
