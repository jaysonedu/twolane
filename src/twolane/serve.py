from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from twolane.export import normalize_export_format, recommendation_csv, recommendation_json
from twolane.service import RecommenderService

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="twolane",
    version="0.2.0",
    description="Two-tower retrieval, second-stage ranking, catalog browse, explanations, and live feedback.",
)
_service: RecommenderService | None = None


class FeedbackIn(BaseModel):
    user_id: int
    item_id: int
    event: str = Field(..., description="like, dislike, hide, click, or restore")


class WatchlistIn(BaseModel):
    user_id: int
    item_id: int


class NoteIn(BaseModel):
    note: str = Field(..., min_length=1, max_length=180)


class SavedSearchIn(BaseModel):
    query: str = ""
    genre: str | None = None
    sort: str | None = None


class TasteIn(BaseModel):
    preferred_genres: list[str] = Field(default_factory=list)
    preferred_item_ids: list[int] = Field(default_factory=list)


class ColdStartIn(BaseModel):
    item_ids: list[int] = Field(..., min_length=1, max_length=5)


class BatchRecommendIn(BaseModel):
    user_ids: list[int] = Field(..., min_length=1, max_length=16)
    k: int = Field(10, ge=1, le=40)
    genre: str | None = None
    year_min: int | None = None
    year_max: int | None = None
    retrieve_k: int | None = Field(None, ge=1, le=200)
    diversify: bool = False
    mmr_lambda: float = Field(0.7, ge=0.0, le=1.0)
    diversity_strength: float | None = Field(None, ge=0.0, le=1.0)
    similarity: str | None = None


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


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


@app.get("/ready")
def ready() -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    payload = service.readiness()
    status = 200 if payload["status"] == "ready" else 503
    return JSONResponse(payload, status_code=status)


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
    diversity_strength: float | None = Query(None, ge=0.0, le=1.0),
    similarity: str | None = Query(None),
    seed_item_ids: str | None = Query(None),
) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    seeds = None
    if seed_item_ids:
        try:
            seeds = [int(part) for part in str(seed_item_ids).split(",") if part.strip()]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="seed_item_ids must be integers") from exc
    try:
        payload = service.recommend(
            user_id=user_id,
            k=k,
            genre=genre,
            year_min=year_min,
            year_max=year_max,
            retrieve_k=retrieve_k,
            diversify=diversify,
            mmr_lambda=mmr_lambda,
            diversity_strength=diversity_strength,
            similarity=similarity,
            seed_item_ids=seeds,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(payload)


@app.get("/recommend/export")
def recommend_export(
    user_id: int = Query(...),
    k: int = Query(10, ge=1, le=40),
    genre: str | None = Query(None),
    year_min: int | None = Query(None),
    year_max: int | None = Query(None),
    retrieve_k: int | None = Query(None, ge=1, le=200),
    diversify: bool = Query(False),
    mmr_lambda: float = Query(0.7, ge=0.0, le=1.0),
    diversity_strength: float | None = Query(None, ge=0.0, le=1.0),
    similarity: str | None = Query(None),
    format: str = Query("json"),
) -> Response:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        export_format = normalize_export_format(format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        payload = service.recommend(
            user_id=user_id,
            k=k,
            genre=genre,
            year_min=year_min,
            year_max=year_max,
            retrieve_k=retrieve_k,
            diversify=diversify,
            mmr_lambda=mmr_lambda,
            diversity_strength=diversity_strength,
            similarity=similarity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    filename = f"twolane-user-{user_id}.{export_format}"
    if export_format == "csv":
        body = recommendation_csv(payload)
        media = "text/csv; charset=utf-8"
    else:
        body = recommendation_json(payload)
        media = "application/json"
    return Response(
        content=body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/recommend/batch")
def recommend_batch(payload: BatchRecommendIn) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.recommend_batch(
            user_ids=payload.user_ids,
            k=payload.k,
            genre=payload.genre,
            year_min=payload.year_min,
            year_max=payload.year_max,
            retrieve_k=payload.retrieve_k,
            diversify=payload.diversify,
            mmr_lambda=payload.mmr_lambda,
            diversity_strength=payload.diversity_strength,
            similarity=payload.similarity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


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


@app.get("/compare/titles")
def compare_titles(
    left_item_id: int = Query(...),
    right_item_id: int = Query(...),
) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        payload = service.compare_titles(left_item_id, right_item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(payload)


@app.get("/compare")
def compare(
    left_user_id: int = Query(...),
    right_user_id: int = Query(...),
    k: int = Query(8, ge=1, le=40),
) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse(service.compare_users(left_user_id, right_user_id, k=k))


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
    sort: str | None = Query(None),
) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        payload = service.catalog_page(
            query=q,
            genre=genre,
            year_min=year_min,
            year_max=year_max,
            limit=limit,
            offset=offset,
            sort=sort,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(payload)


@app.get("/catalog/stats")
def catalog_stats_endpoint() -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.catalog_overview()


@app.get("/catalog/genres")
def catalog_genres_endpoint() -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.catalog_genres_browse()


@app.get("/catalog/years")
def catalog_years_endpoint() -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.catalog_years_browse()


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


@app.get("/items/{item_id}/detail")
def title_detail(item_id: int, k: int = Query(6, ge=1, le=40)) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        payload = service.title_detail(item_id, k=k)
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


@app.get("/metrics/view")
def metrics_view() -> FileResponse:
    return FileResponse(STATIC_DIR / "metrics.html")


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


@app.get("/users/{user_id}/recommendations")
def user_recommendations(user_id: int, limit: int = Query(8, ge=1, le=40)) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.recommendation_log(user_id, limit=limit)


@app.get("/users/{user_id}/feedback")
def user_feedback(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"user_id": user_id, "feedback": service.user_feedback(user_id)}


@app.get("/users/{user_id}/hidden")
def user_hidden(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_hidden(user_id)


@app.post("/users/{user_id}/hidden/{item_id}/restore")
def restore_hidden(user_id: int, item_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.restore_hidden(user_id, item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.get("/users/{user_id}/cold-start")
def user_cold_start(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_cold_start(user_id)


@app.post("/users/{user_id}/cold-start")
def save_cold_start(user_id: int, payload: ColdStartIn) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.save_cold_start(user_id, payload.item_ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.get("/users/{user_id}/genre-profile")
def user_genre_profile(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_genre_profile(user_id)


@app.get("/users/{user_id}/taste")
def user_taste(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_taste(user_id)


@app.put("/users/{user_id}/taste")
def save_taste(user_id: int, payload: TasteIn) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.save_taste(user_id, payload.preferred_genres, payload.preferred_item_ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.get("/users/{user_id}/notes")
def user_notes(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_notes(user_id)


@app.get("/users/{user_id}/notes/{item_id}")
def user_note(user_id: int, item_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.user_note(user_id, item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.put("/users/{user_id}/notes/{item_id}")
def save_note(user_id: int, item_id: int, payload: NoteIn) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.save_note(user_id, item_id, payload.note)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.delete("/users/{user_id}/notes/{item_id}")
def clear_note(user_id: int, item_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.clear_note(user_id, item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.get("/users/{user_id}/queue")
def user_queue(
    user_id: int,
    k: int = Query(6, ge=1, le=8),
    refresh: bool = Query(False),
) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_queue(user_id, k=k, refresh=refresh)


@app.post("/users/{user_id}/queue/next")
def queue_next(user_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.step_queue(user_id, 1)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.post("/users/{user_id}/queue/back")
def queue_back(user_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.step_queue(user_id, -1)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.post("/users/{user_id}/queue/view")
def queue_view(user_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.view_queue_title(user_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.get("/users/{user_id}/recent")
def user_recent(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_recent(user_id)


@app.post("/users/{user_id}/recent/{item_id}")
def record_recent(user_id: int, item_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.record_recent(user_id, item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.get("/users/{user_id}/saved-searches")
def user_saved_searches(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_saved_searches(user_id)


@app.post("/users/{user_id}/saved-searches")
def save_search(user_id: int, payload: SavedSearchIn) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.save_search(
            user_id,
            query=payload.query,
            genre=payload.genre,
            sort=payload.sort,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.post("/users/{user_id}/saved-searches/{search_id}/run")
def run_saved_search(user_id: int, search_id: int, limit: int = Query(8, ge=1, le=50)) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.run_saved_search(user_id, search_id, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.delete("/users/{user_id}/saved-searches/{search_id}")
def delete_saved_search(user_id: int, search_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.delete_saved_search(user_id, search_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.get("/users/{user_id}/watchlist")
def user_watchlist(user_id: int) -> dict:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.user_watchlist(user_id)


@app.post("/watchlist")
def add_watchlist(payload: WatchlistIn) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.add_watchlist(payload.user_id, payload.item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.delete("/users/{user_id}/watchlist/{item_id}")
def remove_watchlist(user_id: int, item_id: int) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.remove_watchlist(user_id, item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


@app.get("/users/{user_id}/watchlist/{item_id}/similar")
def watchlist_similar(user_id: int, item_id: int, k: int = Query(8, ge=1, le=40)) -> JSONResponse:
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = service.watchlist_similar(user_id, item_id, k=k)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(result)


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


def call_service(fn):
    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        return JSONResponse(fn(service))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/recommend/diversity-sweep")
def diversity_sweep(
    user_id: int = Query(...),
    k: int = Query(10, ge=1, le=40),
    similarity: str | None = Query(None),
    genre: str | None = Query(None),
    year_min: int | None = Query(None),
    year_max: int | None = Query(None),
    retrieve_k: int | None = Query(None, ge=1, le=200),
) -> JSONResponse:
    return call_service(
        lambda service: service.diversity_sweep(user_id, k, similarity, genre, year_min, year_max, retrieve_k)
    )


@app.get("/metrics/beyond-accuracy")
def beyond_accuracy_metrics(k: int = Query(10, ge=1, le=40)) -> JSONResponse:
    return call_service(lambda service: service.beyond_accuracy(k))


class GroupIn(BaseModel):
    user_ids: list[int] = Field(..., min_length=2, max_length=8)
    k: int = Field(10, ge=1, le=40)
    aggregation: str = "average"
    genre: str | None = None


@app.post("/recommend/group")
def group_recommend(payload: GroupIn) -> JSONResponse:
    return call_service(
        lambda service: service.group_recommend(payload.user_ids, payload.k, payload.aggregation, payload.genre)
    )


class WhatIfIn(BaseModel):
    add_item_ids: list[int] = Field(default_factory=list, max_length=10)
    remove_item_ids: list[int] = Field(default_factory=list, max_length=10)
    k: int = Field(10, ge=1, le=40)
    influence: float = Field(0.5, ge=0.0, le=1.0)


@app.get("/users/{user_id}/what-if")
def what_if_options(user_id: int) -> JSONResponse:
    return call_service(lambda service: service.what_if_options(user_id))


@app.post("/users/{user_id}/what-if")
def what_if(user_id: int, payload: WhatIfIn) -> JSONResponse:
    return call_service(
        lambda service: service.what_if(
            user_id, payload.add_item_ids, payload.remove_item_ids, payload.k, payload.influence
        )
    )
