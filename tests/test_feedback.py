"""Tests that /feedback persists to the DB (no LM, in-memory sqlite)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, SessionLocal
from app.models.feedback import Feedback


def _session() -> Session:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def test_feedback_model_roundtrip() -> None:
    s = _session()
    s.add(
        Feedback(
            query_id="qry_1", rating=5, feedback="great", corrections={"fix": 1}, request_id="r1"
        )
    )
    s.commit()
    rows = s.execute(select(Feedback)).scalars().all()
    assert len(rows) == 1
    assert rows[0].rating == 5
    assert rows[0].corrections == {"fix": 1}
    assert rows[0].created_at is not None


def test_submit_feedback_persists(client: TestClient) -> None:
    body = {"query_id": "qry_http", "rating": 4, "corrections": {"answer": "5"}}
    resp = client.post("/api/v1/feedback", json=body, headers={"X-Request-ID": "corr-1"})
    assert resp.status_code == 200, resp.text
    with SessionLocal() as s:
        row = s.execute(select(Feedback).where(Feedback.query_id == "qry_http")).scalar_one()
        assert (row.rating, row.corrections, row.request_id) == (4, {"answer": "5"}, "corr-1")


@pytest.mark.parametrize(
    "field",
    [
        {"query_id": "q" * 65},
        {"query_id": ""},
        {"feedback": "x" * 4_001},
        {"corrections": {"blob": "x" * 20_000}},
        {"rating": 6},
    ],
)
def test_feedback_is_bounded(client: TestClient, field: dict[str, object]) -> None:
    """The endpoint is public and writes to the database."""
    body = {"query_id": "qry_1", "rating": 4, **field}
    assert client.post("/api/v1/feedback", json=body).status_code == 422
