"""Integration tests for /api/health routes."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from output.api.app import create_app


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


# ---------------------------------------------------------------------------
# Liveness probe — GET /api/health
# ---------------------------------------------------------------------------


class TestLivenessProbe:
    def test_returns_200(self, client: TestClient) -> None:
        r = client.get("/api/health")
        assert r.status_code == 200

    def test_status_is_ok(self, client: TestClient) -> None:
        r = client.get("/api/health")
        assert r.json()["status"] == "ok"

    def test_has_version_field(self, client: TestClient) -> None:
        r = client.get("/api/health")
        assert "version" in r.json()

    def test_version_is_string(self, client: TestClient) -> None:
        r = client.get("/api/health")
        assert isinstance(r.json()["version"], str)

    def test_returns_json(self, client: TestClient) -> None:
        r = client.get("/api/health")
        assert r.headers["content-type"].startswith("application/json")


# ---------------------------------------------------------------------------
# Storage health — GET /api/health/storage
# ---------------------------------------------------------------------------


class TestStorageHealthRoute:
    def test_returns_200(self, client: TestClient) -> None:
        r = client.get("/api/health/storage")
        assert r.status_code == 200

    def test_has_checks_list(self, client: TestClient) -> None:
        r = client.get("/api/health/storage")
        data = r.json()
        assert "checks" in data
        assert isinstance(data["checks"], list)

    def test_checks_duckdb(self, client: TestClient) -> None:
        r = client.get("/api/health/storage")
        services = [c["service"] for c in r.json()["checks"]]
        assert "duckdb" in services

    def test_checks_sqlite(self, client: TestClient) -> None:
        r = client.get("/api/health/storage")
        services = [c["service"] for c in r.json()["checks"]]
        assert "sqlite" in services

    def test_each_check_has_healthy_bool(self, client: TestClient) -> None:
        r = client.get("/api/health/storage")
        for check in r.json()["checks"]:
            assert isinstance(check["healthy"], bool)

    def test_degraded_when_duckdb_fails(self) -> None:
        client = TestClient(create_app())
        with patch(
            "storage.timeseries_db.TimeSeriesDB._get_conn",
            side_effect=Exception("DuckDB unavailable"),
        ):
            r = client.get("/api/health/storage")
        assert r.json()["status"] == "degraded"

    def test_duckdb_check_unhealthy_on_failure(self) -> None:
        client = TestClient(create_app())
        with patch(
            "storage.timeseries_db.TimeSeriesDB._get_conn",
            side_effect=Exception("DuckDB unavailable"),
        ):
            r = client.get("/api/health/storage")
        duckdb_check = next(c for c in r.json()["checks"] if c["service"] == "duckdb")
        assert duckdb_check["healthy"] is False

    def test_degraded_when_sqlite_fails(self) -> None:
        client = TestClient(create_app())
        with patch(
            "storage.document_store.DocumentStore._get_conn",
            side_effect=Exception("SQLite unavailable"),
        ):
            r = client.get("/api/health/storage")
        assert r.json()["status"] == "degraded"


# ---------------------------------------------------------------------------
# Config health — GET /api/health/config
# ---------------------------------------------------------------------------


class TestConfigHealthRoute:
    def test_returns_200(self, client: TestClient) -> None:
        r = client.get("/api/health/config")
        assert r.status_code == 200

    def test_has_checks_list(self, client: TestClient) -> None:
        r = client.get("/api/health/config")
        assert isinstance(r.json()["checks"], list)

    def test_checks_anthropic_key(self, client: TestClient) -> None:
        r = client.get("/api/health/config")
        services = [c["service"] for c in r.json()["checks"]]
        assert "anthropic" in services

    def test_checks_coingecko_key(self, client: TestClient) -> None:
        r = client.get("/api/health/config")
        services = [c["service"] for c in r.json()["checks"]]
        assert "coingecko" in services

    def test_ok_when_all_keys_set(self) -> None:
        saved = {
            k: os.environ.pop(k, None)
            for k in ("ANTHROPIC_API_KEY", "COINGECKO_API_KEY", "BINANCE_API_KEY")
        }
        try:
            os.environ["ANTHROPIC_API_KEY"] = "sk-test"
            os.environ["COINGECKO_API_KEY"] = "cg-test"
            os.environ["BINANCE_API_KEY"] = "bn-test"
            r = TestClient(create_app()).get("/api/health/config")
            assert r.json()["status"] == "ok"
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v
                else:
                    os.environ.pop(k, None)

    def test_degraded_when_key_missing(self) -> None:
        saved = {
            k: os.environ.pop(k, None)
            for k in ("ANTHROPIC_API_KEY", "COINGECKO_API_KEY", "BINANCE_API_KEY")
        }
        try:
            r = TestClient(create_app()).get("/api/health/config")
            assert r.json()["status"] == "degraded"
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v
