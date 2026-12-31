"""Shared by all tests: none of them may open the project's real database."""

from collections.abc import Iterator

import pytest
from sqlalchemy import event

from app.api.database import engine


@pytest.fixture(scope="session", autouse=True)
def real_database_is_off_limits() -> Iterator[None]:
    def refuse(*args: object) -> None:
        pytest.fail("a test tried to open the real database")

    event.listen(engine, "do_connect", refuse)
    yield
    event.remove(engine, "do_connect", refuse)
