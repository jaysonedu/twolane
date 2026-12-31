from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from twolane.service import RecommenderService

app = FastAPI(title="twolane", version="0.1.0")
_service: RecommenderService | None = None


def get_service() -> RecommenderService:
    global _service
    if _service is None:
        _service = RecommenderService()
    return _service


def reset_service(service: RecommenderService | None = None) -> None:
    global _service
    _service = service


@app.get("/health")
def health() -> dict[str, str]:
    try:
        get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok"}


@app.get("/recommend")
def recommend(user_id: int = Query(...), k: int = Query(10, ge=1, le=40)) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    payload = service.recommend(user_id=user_id, k=k)
    return JSONResponse(payload)


@app.get("/metrics")
def metrics() -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.metrics()


@app.get("/users")
def users() -> dict[str, list[int]]:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"user_ids": service.known_user_ids()}
