"""FastAPI service exposing health, readiness, latest prediction, metrics, and agent status."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nvda_ml.agent import OperationalAgent
from nvda_ml.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    agent = OperationalAgent(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        agent.start()
        try:
            yield
        finally:
            agent.stop()

    app = FastAPI(
        title="NVDA Market Intelligence API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    app.state.agent = agent
    app.state.settings = cfg

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "roll_no": cfg.roll_no}

    @app.get("/ready")
    def ready() -> Response:
        is_ready = agent.ready
        model_version = (
            agent.model_manifest.get("model_version") if agent.model_manifest else None
        )
        body = {"ready": is_ready, "model_version": model_version}
        return JSONResponse(content=body, status_code=200 if is_ready else 503)

    @app.get("/prediction/latest")
    def prediction_latest() -> dict:
        latest = agent.get_latest_prediction()
        if latest is None:
            raise HTTPException(status_code=404, detail="No prediction attempted yet")
        return latest

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def agent_status() -> dict:
        return agent.get_status()

    return app


app = create_app()
