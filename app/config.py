"""Application configuration via Pydantic Settings v2.

Provider-key validation is intentionally minimal here: DSPy / LiteLLM handle
provider auth at request time, and missing keys surface as 4xx errors from the
provider rather than as startup failures. What *is* validated fails closed: an
unknown ``ENVIRONMENT``, an unparseable ``RATE_LIMIT``, a weak JWT secret while
auth is enforced, or a production deployment without an explicit
``ALLOWED_ORIGINS`` stops startup instead of quietly running with less protection.
"""

from __future__ import annotations

import json
import logging
import os
import re
from enum import StrEnum
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from limits import parse_many
from pydantic import Field, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Provider keys and the DSPY_LM_* / RAG_* / CODE_SANDBOX_* variables are read from
# the process environment, not from ``Settings``. Loading .env here covers every
# entry point (server, CLI, MCP server, scripts) before anything reads them.
load_dotenv(".env")


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogFormat(StrEnum):
    JSON = "json"
    TEXT = "text"


# Comma-separated in the environment (``GET,POST``); a JSON array works too.
# NoDecode stops pydantic-settings from insisting on JSON before we see the value.
CsvList = Annotated[list[str], NoDecode]

_DEFAULT_JWT_SECRET_KEY = "jwt-secret-change-in-production"
_MIN_JWT_SECRET_LENGTH = 32
# Matches the values shipped in the env templates and similar stand-ins.
_PLACEHOLDER_SECRET = re.compile(r"change[-_ ]?(this|me|in)|replace[-_ ]?(with|me)", re.IGNORECASE)


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        validate_assignment=True,
    )

    # Application identity
    APP_NAME: str = "DSPy SME Expert"
    API_VERSION: str = "3.1.0"
    API_PREFIX: str = "/api/v1"
    DESCRIPTION: str = "DSPy-powered multi-expert SME system with FastAPI, MLflow, and LiteLLM."

    # Environment
    ENVIRONMENT: Environment = Environment.DEVELOPMENT

    # Server
    API_HOST: str = Field(default="0.0.0.0", alias="HOST")
    API_PORT: int = Field(default=8000, alias="PORT")
    API_WORKERS: int = Field(default=1, alias="WORKERS")
    API_RELOAD: bool = Field(default=True, alias="RELOAD")

    # Security
    JWT_SECRET_KEY: str = _DEFAULT_JWT_SECRET_KEY
    JWT_ALGORITHM: Literal[
        "HS256", "HS384", "HS512", "RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "EdDSA"
    ] = "HS256"
    ENABLE_AUTHENTICATION: bool = False
    # The routes that spend provider tokens are public by default (rate-limited
    # only). Turn this on to require a valid bearer token, of any role, on them.
    REQUIRE_AUTH_FOR_QUERIES: bool = False

    # CORS
    ALLOWED_ORIGINS: CsvList = Field(default_factory=list)
    ALLOW_CREDENTIALS: bool = False
    ALLOWED_METHODS: CsvList = Field(default_factory=lambda: ["GET", "POST", "OPTIONS"])
    ALLOWED_HEADERS: CsvList = Field(default_factory=lambda: ["Authorization", "Content-Type"])

    # Logging
    LOG_LEVEL: LogLevel = LogLevel.INFO
    LOG_FORMAT: LogFormat = LogFormat.JSON

    # OpenAPI
    DOCS_URL: str = "/docs"
    REDOC_URL: str = "/redoc"
    OPENAPI_URL: str = "/openapi.json"

    # Rate limiting. The limiter reads both on each request (app/limiter.py).
    # Paid routes use RATE_LIMIT; ENABLE_RATE_LIMITING=false disables it.
    RATE_LIMIT: str = "100/minute"
    ENABLE_RATE_LIMITING: bool = True

    # Database / Redis
    DATABASE_URL: str = "sqlite:///./dspy_sme.db"
    # Shared storage for the rate limiter. Without it each worker counts alone.
    REDIS_URL: str | None = None

    # Performance
    MAX_CONCURRENT_REQUESTS: int = 8

    # MLflow (opt-in)
    MLFLOW_TRACKING_URI: str | None = None
    MLFLOW_EXPERIMENT_NAME: str = "dspy-sme-expert"

    @field_validator("ALLOWED_ORIGINS", "ALLOWED_METHODS", "ALLOWED_HEADERS", mode="before")
    @classmethod
    def _split_csv(cls, v: Any) -> Any:
        if not isinstance(v, str):
            return v
        if v.lstrip().startswith("["):
            return json.loads(v)
        return [item.strip() for item in v.split(",") if item.strip()]

    @field_validator("ENVIRONMENT", "LOG_FORMAT", mode="before")
    @classmethod
    def _lowercase(cls, v: Any) -> Any:
        # No fallback for unknown values: "prod" silently meaning "development"
        # would switch authentication off.
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def _db_default(cls, v: Any) -> Any:
        return v or cls.model_fields["DATABASE_URL"].default

    @field_validator("RATE_LIMIT")
    @classmethod
    def _parseable_rate_limit(cls, v: str) -> str:
        # SlowAPI only logs a limit it cannot parse, and then does not limit.
        parse_many(v)
        return v

    @model_validator(mode="after")
    def _validate_security(self) -> Settings:
        if self.is_production and (not self.ALLOWED_ORIGINS or "*" in self.ALLOWED_ORIGINS):
            raise ValueError("ALLOWED_ORIGINS must be an explicit allowlist (no '*') in production")
        if self.auth_enforced or self.REQUIRE_AUTH_FOR_QUERIES:
            secret = self.JWT_SECRET_KEY
            if len(secret) < _MIN_JWT_SECRET_LENGTH or _PLACEHOLDER_SECRET.search(secret):
                raise ValueError(
                    "JWT_SECRET_KEY must be a real secret of at least "
                    f"{_MIN_JWT_SECRET_LENGTH} characters when authentication is enforced "
                    "(generate one with: openssl rand -hex 32)"
                )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == Environment.PRODUCTION

    @property
    def auth_enforced(self) -> bool:
        """Role checks apply when enabled, and always outside development and testing."""
        return (
            self.ENABLE_AUTHENTICATION
            or self.is_production
            or self.ENVIRONMENT == Environment.STAGING
        )


settings = Settings()

# Basic root logging — full structured config lives in observability.configure_logging.
logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL.value), force=False)
for noisy in ("httpx", "httpcore", "litellm", "urllib3", "asyncio"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

# Surface MLflow tracking URI as an env var so DSPy/MLflow pick it up downstream.
if settings.MLFLOW_TRACKING_URI and "MLFLOW_TRACKING_URI" not in os.environ:
    os.environ["MLFLOW_TRACKING_URI"] = settings.MLFLOW_TRACKING_URI
