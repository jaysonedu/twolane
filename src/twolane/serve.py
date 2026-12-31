from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from twolane.service import RecommenderService

STATIC_DIR = Path(__file__).resolve().parent / "static"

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


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    try:
        get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok"}


@app.get("/recommend")
def recommend(
    user_id: int = Query(...),
    k: int = Query(10, ge=1, le=40),
    genre: str | None = Query(None),
) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    payload = service.recommend(user_id=user_id, k=k, genre=genre)
    return JSONResponse(payload)


@app.get("/similar")
def similar(item_id: int = Query(...), k: int = Query(8, ge=1, le=40)) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        payload = service.similar(item_id=item_id, k=k)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(payload)


@app.get("/genres")
def genres() -> dict[str, list[str]]:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"genres": service.catalog_genres()}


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


@app.get("/users/{user_id}")
def user_profile(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_profile(user_id)
