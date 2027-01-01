"""HTTP surface: decide, inspect calibrations, expose metrics."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from gateway.config import Settings
from gateway.engines.base import Engine
from gateway.engines.mock import MockEngine
from gateway.metrics import record_calibration, record_decision, record_redactions
from gateway.redaction import redact
from gateway.service import GatewayService
from gateway.tasks import task_from_utterance


class DecideRequest(BaseModel):
    """A request to route one utterance to a tool."""

    utterance: str = Field(min_length=1, max_length=2000)
    alpha: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Risk budget: tolerated error rate among autonomous actions.",
    )


class DecideResponse(BaseModel):
    """The gateway's answer, with the evidence that licensed it."""

    decision: str
    tool: str
    args: dict[str, Any]
    score: float
    threshold: float
    alpha: float
    n_samples: int
    n_agree: int
    artifact_id: str
    feasible: bool
    redacted_kinds: list[str]
    redacted_count: int


def get_service(request: Request) -> GatewayService:
    """Resolve the service held on application state.

    Defined at module scope on purpose: ``from __future__ import annotations``
    turns every annotation into a string, and FastAPI resolves those against
    module globals. A dependency alias declared inside the factory would not
    be visible there, and the parameter would silently degrade into a query
    parameter.
    """
    service: GatewayService = request.app.state.gateway
    return service


#: Injected gateway service.
Svc = Annotated[GatewayService, Depends(get_service)]


def build_engine(settings: Settings) -> Engine:
    """Construct the engine named in settings."""
    if settings.engine == "mock":
        return MockEngine(seed=settings.seed)
    if settings.engine == "claude":
        from gateway.engines.claude import ClaudeEngine

        return ClaudeEngine()
    raise ValueError(f"unknown engine {settings.engine!r}; expected 'mock' or 'claude'")


def create_app(service: GatewayService | None = None, settings: Settings | None = None) -> FastAPI:
    """Build the application, optionally against an injected service."""
    resolved = settings or Settings.from_env()
    gateway = service or GatewayService(build_engine(resolved), resolved)

    app = FastAPI(
        title="Conformal Abstention Gateway",
        version="0.1.0",
        summary="Risk-controlled autonomy for agent tool calls.",
    )

    app.state.gateway = gateway

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        """Prometheus scrape endpoint."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/decide", response_model=DecideResponse)
    def decide_route(request: DecideRequest, svc: Svc) -> DecideResponse:
        """Route an utterance, acting only when the risk budget allows."""
        alpha = request.alpha if request.alpha is not None else resolved.default_alpha

        # Strip identifiers before anything leaves for the model, and put
        # them back only in what we hand to the caller.
        safe_utterance, report = redact(request.utterance)
        task = task_from_utterance(safe_utterance)

        calibration = svc.calibration_for(alpha)
        result = svc.decide(task, alpha)

        record_calibration(alpha, calibration.threshold, calibration.artifact.n_calibration)
        record_decision(result.decision.value, alpha, result.proposal.score)
        record_redactions(report.counts)

        return DecideResponse(
            decision=result.decision.value,
            tool=result.proposal.call.tool,
            args=report.restore_args(result.proposal.call.args),
            score=result.proposal.score,
            threshold=result.threshold,
            alpha=alpha,
            n_samples=result.proposal.n_samples,
            n_agree=result.proposal.n_agree,
            artifact_id=result.artifact_id,
            feasible=calibration.artifact.feasible,
            redacted_kinds=report.kinds,
            redacted_count=report.total,
        )

    @app.get("/v1/artifacts")
    def list_artifacts(svc: Svc) -> dict[str, list[str]]:
        """Every calibration artifact this gateway has written."""
        return {"artifact_ids": svc.store.list_ids()}

    @app.get("/v1/artifacts/{artifact_id}")
    def get_artifact(artifact_id: str, svc: Svc) -> dict[str, Any]:
        """Fetch one artifact, including its full calibration trace."""
        try:
            return svc.store.load(artifact_id).to_json()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
