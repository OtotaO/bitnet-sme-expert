"""Application exceptions and the handlers that turn errors into JSON.

Every error body has the same shape: ``{error, code, message, details, path,
method}``. Routes under ``/v1`` use OpenAI's shape instead (see ``app/main.py``).
"""

from __future__ import annotations

import logging
import uuid
from enum import StrEnum
from typing import Any

import dspy
import openai
from fastapi import Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

logger = logging.getLogger(__name__)


class ErrorCode(StrEnum):
    INTERNAL_SERVER_ERROR = "INTERNAL_SERVER_ERROR"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"


class AppException(Exception):
    """An error with a status and a message that are safe to show the caller."""

    def __init__(
        self,
        message: str,
        code: ErrorCode = ErrorCode.INTERNAL_SERVER_ERROR,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class UpstreamModelException(AppException):
    """The model provider failed, or answered with something unusable.

    Only the exception *type* reaches the caller: provider messages can quote
    keys, endpoints and prompts.
    """

    def __init__(self, cause: BaseException) -> None:
        super().__init__(
            f"Upstream model error ({type(cause).__name__}).",
            code=ErrorCode.UPSTREAM_ERROR,
            status_code=status.HTTP_502_BAD_GATEWAY,
        )


def is_upstream_error(exc: BaseException) -> bool:
    """Whether ``exc`` came from the provider rather than from this service.

    LiteLLM maps every provider's errors onto the ``openai`` exception types;
    DSPy raises ``AdapterParseError`` for a completion it cannot parse.
    """
    return isinstance(exc, openai.OpenAIError | dspy.utils.exceptions.AdapterParseError)


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    message: Any,
    details: dict[str, Any] | None = None,
    headers: Any = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": True,
            "code": code,
            "message": message,
            "details": details or {},
            "path": request.url.path,
            "method": request.method,
        },
        headers=headers,
    )


async def app_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppException)
    logger.error(
        "app.exception",
        extra={"error_code": exc.code.value, "status_code": exc.status_code, "error": exc.message},
    )
    return _error_response(request, exc.status_code, exc.code.value, exc.message, exc.details)


async def validation_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Report which *request* fields are invalid, without echoing their values."""
    assert isinstance(exc, RequestValidationError)
    errors = [{k: e[k] for k in ("type", "loc", "msg") if k in e} for e in exc.errors()]
    logger.warning("request.invalid", extra={"path": request.url.path, "errors": errors})
    return _error_response(
        request,
        422,
        ErrorCode.VALIDATION_ERROR.value,
        "Request validation failed",
        {"validation_errors": jsonable_encoder(errors)},
    )


async def http_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle HTTP errors raised by routes *and* by the router itself (404, 405)."""
    assert isinstance(exc, HTTPException)
    logger.log(
        logging.ERROR if exc.status_code >= 500 else logging.INFO,
        "http.exception",
        extra={"status_code": exc.status_code, "path": request.url.path, "detail": exc.detail},
    )
    # The headers carry protocol meaning: WWW-Authenticate on 401, Allow on 405.
    return _error_response(
        request, exc.status_code, f"HTTP_{exc.status_code}", exc.detail, headers=exc.headers
    )


async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle anything unexpected: log it all, tell the caller only a correlation id."""
    error_id = f"err_{uuid.uuid4().hex[:16]}"
    logger.error(
        "unexpected.exception",
        exc_info=exc,
        extra={"error_id": error_id, "path": request.url.path, "method": request.method},
    )
    return _error_response(
        request,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        ErrorCode.INTERNAL_SERVER_ERROR.value,
        "An unexpected error occurred",
        {"error_id": error_id},
    )
