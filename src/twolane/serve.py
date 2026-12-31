from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from twolane.service import RecommenderService

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="twolane", version="0.1.0")
_service: RecommenderService | None = None


class FeedbackIn(BaseModel):
    user_id: int
    item_id: int
    event: str = Field(..., description="like, dislike, hide, or click")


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
    year_min: int | None = Query(None),
    year_max: int | None = Query(None),
    retrieve_k: int | None = Query(None, ge=1, le=200),
    diversify: bool = Query(False),
    mmr_lambda: float = Query(0.7, ge=0.0, le=1.0),
) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    payload = service.recommend(
        user_id=user_id,
        k=k,
        genre=genre,
        year_min=year_min,
        year_max=year_max,
        retrieve_k=retrieve_k,
        diversify=diversify,
        mmr_lambda=mmr_lambda,
    )
    return JSONResponse(payload)


@app.get("/explain")
def explain(user_id: int = Query(...), item_id: int = Query(...)) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        payload = service.explain_item(user_id=user_id, item_id=item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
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


@app.get("/catalog")
def catalog(
    q: str | None = Query(None),
    genre: str | None = Query(None),
    year_min: int | None = Query(None),
    year_max: int | None = Query(None),
    limit: int = Query(20, ge=1, le=50),
    offset: int = Query(0, ge=0),
) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse(
        service.catalog_page(
            query=q,
            genre=genre,
            year_min=year_min,
            year_max=year_max,
            limit=limit,
            offset=offset,
        )
    )


@app.get("/catalog/stats")
def catalog_stats_endpoint() -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.catalog_overview()


@app.get("/items/{item_id}")
def item_detail(item_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        return service.item_detail(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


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


@app.get("/users/{user_id}/feedback")
def user_feedback(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"user_id": user_id, "feedback": service.user_feedback(user_id)}


@app.post("/feedback")
def record_feedback(payload: FeedbackIn) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.record_feedback(payload.user_id, payload.item_id, payload.event)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)
