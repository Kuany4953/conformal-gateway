"""End-to-end tests for the HTTP surface."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gateway.config import Settings
from gateway.engines.mock import MockEngine
from gateway.server import build_engine, create_app
from gateway.service import GatewayService


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        artifact_dir=tmp_path,
        n_samples=8,
        delta=0.05,
        default_alpha=0.10,
        calibration_tasks=400,
        seed=0,
        engine="mock",
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    service = GatewayService(MockEngine(seed=settings.seed), settings)
    with TestClient(create_app(service=service, settings=settings)) as c:
        yield c


class TestHealthAndMetrics:
    def test_healthz(self, client: TestClient) -> None:
        assert client.get("/healthz").json() == {"status": "ok"}

    def test_metrics_exposes_prometheus_text(self, client: TestClient) -> None:
        client.post("/v1/decide", json={"utterance": "buy the shea butter"})
        body = client.get("/metrics").text
        assert "gateway_decisions_total" in body
        assert "gateway_threshold" in body


class TestDecide:
    def test_returns_a_decision_with_provenance(self, client: TestClient) -> None:
        response = client.post("/v1/decide", json={"utterance": "find me some shea butter"})
        assert response.status_code == 200
        body = response.json()
        assert body["decision"] in {"act", "escalate"}
        assert 0.0 <= body["score"] <= 1.0
        assert body["n_agree"] <= body["n_samples"]
        assert len(body["artifact_id"]) == 16

    def test_is_deterministic(self, client: TestClient) -> None:
        payload = {"utterance": "add kente cloth to my basket", "alpha": 0.1}
        first = client.post("/v1/decide", json=payload).json()
        second = client.post("/v1/decide", json=payload).json()
        assert first == second

    def test_tighter_budget_never_acts_more_readily(self, client: TestClient) -> None:
        utterance = "sort out my plantain chips order"
        loose = client.post("/v1/decide", json={"utterance": utterance, "alpha": 0.3}).json()
        tight = client.post("/v1/decide", json={"utterance": utterance, "alpha": 0.02}).json()
        assert tight["threshold"] >= loose["threshold"]
        if tight["decision"] == "act":
            assert loose["decision"] == "act"

    def test_uses_default_alpha_when_omitted(self, client: TestClient) -> None:
        body = client.post("/v1/decide", json={"utterance": "log me out"}).json()
        assert body["alpha"] == pytest.approx(0.10)

    @pytest.mark.parametrize("payload", [{"utterance": ""}, {"utterance": "hi", "alpha": 0.0},
                                         {"utterance": "hi", "alpha": 1.0}, {}])
    def test_rejects_invalid_payloads(self, client: TestClient, payload: dict[str, object]) -> None:
        assert client.post("/v1/decide", json=payload).status_code == 422


class TestRedactionInRequestPath:
    def test_identifiers_are_reported(self, client: TestClient) -> None:
        body = client.post(
            "/v1/decide",
            json={"utterance": "ship the shea butter to kuany@trincoll.edu", "alpha": 0.1},
        ).json()
        assert body["redacted_count"] == 1
        assert body["redacted_kinds"] == ["EMAIL"]

    def test_caller_gets_original_values_back(self, client: TestClient) -> None:
        body = client.post(
            "/v1/decide",
            json={"utterance": "mail kuany@trincoll.edu", "alpha": 0.1},
        ).json()
        # The model saw a placeholder; the caller sees their own value.
        assert "kuany@trincoll.edu" in body["args"]["query"]
        assert "[EMAIL_1]" not in body["args"]["query"]

    def test_clean_utterance_reports_nothing(self, client: TestClient) -> None:
        body = client.post("/v1/decide", json={"utterance": "sign me in"}).json()
        assert body["redacted_count"] == 0
        assert body["redacted_kinds"] == []

    def test_redaction_counter_is_exported(self, client: TestClient) -> None:
        client.post("/v1/decide", json={"utterance": "call (860) 797-2088"})
        assert "gateway_redactions_total" in client.get("/metrics").text


class TestArtifacts:
    def test_lists_and_fetches(self, client: TestClient) -> None:
        client.post("/v1/decide", json={"utterance": "buy the shea butter", "alpha": 0.1})
        ids = client.get("/v1/artifacts").json()["artifact_ids"]
        assert ids
        artifact = client.get(f"/v1/artifacts/{ids[0]}").json()
        assert artifact["artifact_id"] == ids[0]
        assert artifact["grid"]

    def test_unknown_artifact_is_404(self, client: TestClient) -> None:
        assert client.get("/v1/artifacts/doesnotexist").status_code == 404


class TestEngineFactory:
    def test_builds_mock(self, settings: Settings) -> None:
        assert isinstance(build_engine(settings), MockEngine)

    def test_rejects_unknown_engine(self, settings: Settings, tmp_path: Path) -> None:
        bad = Settings(
            artifact_dir=tmp_path, n_samples=8, delta=0.05, default_alpha=0.1,
            calibration_tasks=10, seed=0, engine="wat",
        )
        with pytest.raises(ValueError, match="unknown engine"):
            build_engine(bad)

    def test_claude_requires_api_key(self, settings: Settings, tmp_path: Path,
                                     monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        claude = Settings(
            artifact_dir=tmp_path, n_samples=8, delta=0.05, default_alpha=0.1,
            calibration_tasks=10, seed=0, engine="claude",
        )
        with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
            build_engine(claude)


class TestSettings:
    def test_reads_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GATEWAY_N_SAMPLES", "16")
        monkeypatch.setenv("GATEWAY_DELTA", "0.01")
        monkeypatch.setenv("GATEWAY_ENGINE", "mock")
        loaded = Settings.from_env()
        assert loaded.n_samples == 16
        assert loaded.delta == 0.01

    def test_defaults_apply(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for key in ("GATEWAY_N_SAMPLES", "GATEWAY_DELTA", "GATEWAY_DEFAULT_ALPHA"):
            monkeypatch.delenv(key, raising=False)
        loaded = Settings.from_env()
        assert loaded.n_samples == 8
        assert loaded.default_alpha == 0.10
