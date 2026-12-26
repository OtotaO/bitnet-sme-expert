"""Registration of the application's exception handlers."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException

from ..core.exceptions import (
    AppException,
    app_exception_handler,
    general_exception_handler,
    http_exception_handler,
    validation_exception_handler,
)


def setup_error_handling(app: FastAPI) -> None:
    """Wire up application exception handlers.

    pydantic's own ``ValidationError`` is deliberately absent: raised inside a
    handler it is a server bug (500), not an invalid request (422). FastAPI
    raises ``RequestValidationError`` for the latter.
    """
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(Exception, general_exception_handler)
