"""Configuration must fail closed, and the shipped templates must actually load."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy.pool import StaticPool

from app.config import Environment, LogFormat, Settings
from app.database import engine_options, sync_url

ROOT = Path(__file__).resolve().parent.parent
STRONG = "k" * 40


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name, raising=False)


def _settings(env_file: Path | None = None, **values: object) -> Settings:
    return Settings(_env_file=env_file, **values)


def test_dev_template_loads_as_is() -> None:
    """``cp .env.example .env`` is the README quickstart; it used to crash at import."""
    loaded = _settings(ROOT / ".env.example")
    assert loaded.ALLOWED_ORIGINS == ["http://localhost:3000"]
    assert loaded.ALLOWED_METHODS == ["GET", "POST", "OPTIONS"]
    assert not loaded.auth_enforced


def test_production_template_loads_only_once_the_secret_is_replaced(tmp_path: Path) -> None:
    template = (ROOT / ".env.production.example").read_text()
    env = tmp_path / ".env"
    env.write_text(template)
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        _settings(env)
    env.write_text(template.replace("REPLACE_WITH_LONG_RANDOM_JWT_SECRET", STRONG))
    loaded = _settings(env)
    assert loaded.is_production and loaded.auth_enforced
    assert sync_url(loaded.DATABASE_URL).drivername == "postgresql+psycopg"


@pytest.mark.parametrize("name", [".env.example", ".env.production.example"])
def test_templates_only_name_settings_that_exist(name: str) -> None:
    """A documented knob nothing reads is worse than no knob."""
    source = "".join(p.read_text() for p in (ROOT / "app").rglob("*.py"))
    external = {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"}
    for line in (ROOT / name).read_text().splitlines():
        key = line.split("=")[0]
        if not line or line.startswith("#") or key in external or key.startswith("DSPY_LM_"):
            continue
        assert re.search(rf"\b{key}\b", source), f"{name} documents {key}, which nothing reads"


@pytest.mark.parametrize("raw", ["GET,POST", " GET , POST ,", '["GET", "POST"]'])
def test_lists_accept_csv_and_json(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("ALLOWED_METHODS", raw)
    assert _settings().ALLOWED_METHODS == ["GET", "POST"]


@pytest.mark.parametrize("value", ["prod", "Prodcution", "", "live"])
def test_unknown_environment_is_an_error(value: str) -> None:
    """It used to mean ``development``, which turns authentication off."""
    with pytest.raises(ValidationError):
        _settings(ENVIRONMENT=value)


def test_environment_and_log_format_ignore_case() -> None:
    loaded = _settings(ENVIRONMENT="Testing", LOG_FORMAT="TEXT")
    assert loaded.ENVIRONMENT is Environment.TESTING
    assert loaded.LOG_FORMAT is LogFormat.TEXT


@pytest.mark.parametrize(
    "secret",
    ["x", "jwt-secret-change-in-production", "REPLACE_WITH_LONG_RANDOM_JWT_SECRET", "changeme" * 8],
)
@pytest.mark.parametrize(
    "mode",
    [
        {"ENVIRONMENT": "production", "ALLOWED_ORIGINS": ["https://a.example"]},
        {"ENVIRONMENT": "staging"},
        {"ENABLE_AUTHENTICATION": True},
        {"REQUIRE_AUTH_FOR_QUERIES": True},
    ],
)
def test_weak_secrets_are_rejected_wherever_tokens_are_checked(
    secret: str, mode: dict[str, object]
) -> None:
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        _settings(JWT_SECRET_KEY=secret, **mode)
    assert _settings(JWT_SECRET_KEY=STRONG, **mode)


@pytest.mark.parametrize(
    "bad", [{"RATE_LIMIT": "lots"}, {"RATE_LIMIT": ""}, {"JWT_ALGORITHM": "none"}]
)
def test_values_that_would_disable_a_protection_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _settings(**bad)


@pytest.mark.parametrize(
    ("raw", "driver"),
    [
        ("postgresql+asyncpg://u:p@db/x", "postgresql+psycopg"),
        ("postgresql://u:p@db/x", "postgresql+psycopg"),
        ("postgres://u:p@db/x", "postgresql+psycopg"),
        ("sqlite+aiosqlite:///./x.db", "sqlite"),
        ("sqlite:///./x.db", "sqlite"),
    ],
)
def test_database_urls_map_to_the_sync_driver(raw: str, driver: str) -> None:
    url = sync_url(raw)
    assert url.drivername == driver
    if "u:p" in raw:
        assert (url.username, url.password, url.database) == ("u", "p", "x")


def test_in_memory_sqlite_is_shared_between_threads() -> None:
    assert engine_options(sync_url("sqlite:///:memory:"))["poolclass"] is StaticPool
    assert "poolclass" not in engine_options(sync_url("sqlite:///./x.db"))
