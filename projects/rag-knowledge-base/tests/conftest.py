import os
from pathlib import Path

import pytest

from ragkb.config import Settings
from ragkb.generation import ExtractiveGenerator
from ragkb.service import RagService

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"
TEST_DATABASE_URL = os.getenv("RAGKB_TEST_DATABASE_URL")


def pytest_collection_modifyitems(config, items):
    if TEST_DATABASE_URL:
        return
    skip = pytest.mark.skip(reason="set RAGKB_TEST_DATABASE_URL to run integration tests")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=TEST_DATABASE_URL or "postgresql://unused",
        embedder="hashing",
        generator="extractive",
    )


@pytest.fixture
def service(settings):
    """A service on an empty index. The test database is wiped before every test."""
    svc = RagService.from_settings(settings, ExtractiveGenerator())
    svc.store.open()
    svc.store.reset()
    svc.store.init()
    yield svc
    svc.store.close()


@pytest.fixture
def indexed(service):
    service.ingest_path(SAMPLE_DOCS)
    return service
