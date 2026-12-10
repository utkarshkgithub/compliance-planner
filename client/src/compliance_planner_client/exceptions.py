"""Typed exceptions for Compliance Planner API and transport failures."""


class CompliancePlannerError(Exception):
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.retry_after = retry_after


class APIConnectionError(CompliancePlannerError):
    retryable = True


class APITimeoutError(CompliancePlannerError):
    retryable = True


class ResponseError(CompliancePlannerError):
    pass


class InvalidRequestError(CompliancePlannerError):
    pass


class BudgetExceededError(CompliancePlannerError):
    pass


class RateLimitedError(CompliancePlannerError):
    retryable = True


class ServiceUnavailableError(CompliancePlannerError):
    retryable = True


class UpstreamTimeoutError(CompliancePlannerError):
    retryable = True


class UpstreamError(CompliancePlannerError):
    retryable = True


class UpstreamRejectedError(UpstreamError):
    retryable = False


class ModelOutputInvalidError(UpstreamError):
    retryable = False


class ServerError(CompliancePlannerError):
    retryable = True
