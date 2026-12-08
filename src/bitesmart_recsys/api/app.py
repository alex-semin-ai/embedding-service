"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import base64
import hmac
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from bitesmart_recsys.embedding import (
    DynamicBatcher,
    Embedder,
    QueueFullError,
    create_embedder,
    with_prefix,
)
from bitesmart_recsys.indexes import create_index
from bitesmart_recsys.recsys import (
    PAYLOAD_SCHEMA,
    Catalog,
    Product,
    RecommendationConfig,
    Recommender,
    load_saved_catalog,
    read_products,
)
from bitesmart_recsys.recsys.config import DietaryConstraints, HardConstraints
from bitesmart_recsys.settings import Settings, get_settings

from .schemas import (
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    ErrorBody,
    ErrorResponse,
    Health,
    IndexAddRequest,
    IndexAddResponse,
    ModelCard,
    ModelList,
    ProductLookupRequest,
    RecommendRequest,
    SearchHit,
    SearchRequest,
    SearchResponse,
    Usage,
)

logger = logging.getLogger(__name__)

MAX_INPUTS = 2048
MAX_CHARS = 20_000  # far above 256 tokens, the rest would be truncated anyway
STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class AppState:
    settings: Settings
    embedder: Embedder
    batcher: DynamicBatcher
    recommender: Recommender | None = None
    counters: dict[str, int] = field(default_factory=lambda: {"requests": 0, "errors": 0})


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        type_: str = "invalid_request_error",
        param: str | None = None,
    ) -> None:
        self.status, self.message, self.type_, self.param = status, message, type_, param


def _untag(tags: list[str]) -> list[str]:
    return [t.split(":", 1)[-1] for t in tags]


def _error(status: int, message: str, type_: str, param: str | None = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(message=message, type=type_, param=param))
    return JSONResponse(status_code=status, content=body.model_dump())


def _build_recommender(settings: Settings, embedder: Embedder) -> Recommender | None:
    if not settings.catalog_path:
        return None
    products = read_products(settings.catalog_path)
    if settings.vectors_path:
        catalog = load_saved_catalog(products, settings.vectors_path, embedder.dim, embedder)
    else:
        catalog = Catalog.from_products(products, embedder)
    if settings.index_backend == "qdrant":
        index = create_index(
            "qdrant",
            url=settings.qdrant_url,
            payload_schema=PAYLOAD_SCHEMA,
            collection="catalog",
            segments=1,  # a small catalog split over many segments would never be indexed
        )
    else:
        index = create_index(settings.index_backend)
    logger.info("building index", extra={"backend": index.name, "products": len(catalog)})
    return Recommender.build(catalog, index)


def create_app(settings: Settings | None = None, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        model = embedder
        if model is None:
            model = await asyncio.to_thread(create_embedder, settings)
        batcher = DynamicBatcher(
            model, settings.max_batch_size, settings.max_wait_ms, settings.max_queue_size
        )
        # build the catalog first, so a failed start leaves no running batcher behind
        recommender = await asyncio.to_thread(_build_recommender, settings, model)
        await batcher.start()
        app.state.s = AppState(settings, model, batcher, recommender)
        logger.info(
            "server ready",
            extra={
                "model": model.model_name,
                "dim": model.dim,
                "web_page": "open /ui in a browser",
            },
        )
        try:
            yield
        finally:
            await batcher.stop()

    app = FastAPI(title="BiteSmart RecSys", version="0.1.0", lifespan=lifespan)
    add_lock = asyncio.Lock()  # one index rebuild at a time

    def state() -> AppState:
        return app.state.s  # type: ignore[no-any-return]

    async def require_key(authorization: Annotated[str | None, Header()] = None) -> None:
        key = settings.api_key
        given = (authorization or "").encode()
        if key and not hmac.compare_digest(given, f"Bearer {key}".encode()):
            raise ApiError(401, "Incorrect API key provided.", "authentication_error")

    Auth = Depends(require_key)  # noqa: N806

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.message, exc.type_, exc.param)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        # report the top-level field only ("input", not "input.str" from the union branch)
        fields = [p for p in first["loc"] if p != "body"]
        param = str(fields[0]) if fields and isinstance(fields[0], str) else None
        return _error(400, str(first["msg"]), "invalid_request_error", param)

    # Starlette's class also covers router 404 and 405, FastAPI's HTTPException subclasses it
    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, str(exc.detail), "invalid_request_error")

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error", extra={"path": request.url.path})
        return _error(500, "The server had an error while processing your request.", "server_error")

    @app.middleware("http")
    async def _log_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        st = getattr(app.state, "s", None)
        if st is not None:
            st.counters["requests"] += 1
            st.counters["errors"] += int(response.status_code >= 400)
        logger.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round(1000 * (time.perf_counter() - started), 2),
            },
        )
        return response

    @app.get("/healthz", response_model=Health)
    async def healthz() -> Health:
        st = state()
        rec = st.recommender
        return Health(
            model=st.embedder.model_name,
            dim=st.embedder.dim,
            catalog_size=len(rec.catalog) if rec else 0,
            index=rec.index.name if rec else None,
        )

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        st = state()
        return {"batcher": st.batcher.stats.as_dict(), **st.counters}

    @app.get("/v1/models", response_model=ModelList, dependencies=[Auth])
    async def models() -> ModelList:
        return ModelList(data=[ModelCard(id=state().embedder.model_name)])

    @app.post("/v1/embeddings", response_model=EmbeddingResponse, dependencies=[Auth])
    async def embeddings(req: EmbeddingRequest) -> EmbeddingResponse:
        st = state()
        if req.model != st.embedder.model_name:
            raise ApiError(
                404, f"The model `{req.model}` does not exist.", "invalid_request_error", "model"
            )
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        # one request must fit into the queue, otherwise it would get 429 forever
        limit = min(MAX_INPUTS, st.settings.max_queue_size)
        if not texts or len(texts) > limit:
            raise ApiError(400, f"input must contain 1 to {limit} items.", param="input")
        if any(len(t) > MAX_CHARS for t in texts):
            raise ApiError(
                400, f"each input must be at most {MAX_CHARS} characters.", param="input"
            )
        if any(not t.strip() for t in texts):
            raise ApiError(400, "input must not contain empty strings.", param="input")
        if req.dimensions is not None and req.dimensions != st.embedder.dim:
            raise ApiError(
                400, f"This model only supports dimensions={st.embedder.dim}.", param="dimensions"
            )
        prepared = [with_prefix(t, st.settings.default_prefix) for t in texts]
        try:
            vectors = await st.batcher.submit(prepared)
        except QueueFullError as exc:
            raise ApiError(429, str(exc), "rate_limit_error") from exc
        except Exception as exc:  # the details go to the log, not to the client
            logger.exception("embedding failed", extra={"inputs": len(texts)})
            raise ApiError(500, "The embedding model failed.", "server_error") from exc
        tokens = await asyncio.to_thread(st.embedder.count_tokens, prepared)
        data = [
            EmbeddingData(
                index=i,
                embedding=(
                    base64.b64encode(np.asarray(v, "<f4").tobytes()).decode()
                    if req.encoding_format == "base64"
                    else v.tolist()
                ),
            )
            for i, v in enumerate(vectors)
        ]
        return EmbeddingResponse(
            data=data,
            model=st.embedder.model_name,
            usage=Usage(prompt_tokens=tokens, total_tokens=tokens),
        )

    def need_recommender() -> Recommender:
        rec = state().recommender
        if rec is None:
            raise ApiError(
                503, "No catalog loaded, set BITESMART_CATALOG_PATH.", "service_unavailable"
            )
        return rec

    async def run_search(req: SearchRequest) -> SearchResponse:
        st = state()
        rec = need_recommender()
        vector = (await st.batcher.submit([with_prefix(req.query, st.settings.default_prefix)]))[0]
        config = RecommendationConfig()
        config.candidate_search.hard_constraints = req.constraints
        config.candidate_search.limit = max(req.k, config.candidate_search.limit)
        config.candidate_search.top_k = min(
            config.candidate_search.top_k, config.candidate_search.limit
        )
        hits = await asyncio.to_thread(rec.search_vector, vector, req.k, config)
        return SearchResponse(
            index=rec.index.name,
            hits=[
                SearchHit(
                    id=h.id,
                    product_name=h.payload["product_name"],
                    brand=h.payload.get("brand"),
                    similarity=round(h.similarity, 6),
                )
                for h in hits
            ],
        )

    @app.post("/v1/search", response_model=SearchResponse, dependencies=[Auth])
    async def search(req: SearchRequest) -> SearchResponse:
        return await run_search(req)

    @app.get("/search", response_model=SearchResponse, dependencies=[Auth])
    async def search_get(
        q: Annotated[str, Query(min_length=1)],
        k: Annotated[int, Query(ge=1, le=200)] = 10,
        vegan: bool = False,
        lactose_free: bool = False,
        exclude_allergen: Annotated[list[str] | None, Query()] = None,
    ) -> SearchResponse:
        constraints = HardConstraints(
            forbidden_allergens=exclude_allergen or [],
            dietary=DietaryConstraints(vegan=vegan, lactose_free=lactose_free),
        )
        return await run_search(SearchRequest(query=q, k=k, constraints=constraints))

    def summary(p: Product) -> dict[str, Any]:
        return {
            "id": p.id,
            "product_name": p.product_name,
            "brand": p.brand,
            "categories": _untag(p.categories_hierarchy),
            "allergens": _untag(p.allergens_hierarchy),
            "traces": _untag(p.traces_hierarchy),
            "labels": _untag(p.labels_tags),
            "countries": _untag(p.countries_tags),
            "ingredients": p.ingredients_text,
            "nutriscore": p.nutriscore_grade,
            "nova": p.nova_group,
            "nutriments": p.nutriments,
        }

    @app.get("/products", dependencies=[Auth])
    async def products(
        q: str = "",
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        """Plain text lookup in the catalog (no embedding), so the web page can pick a product."""
        rec = need_recommender()
        total, page = rec.catalog.find(q, limit, offset)
        return {"total": total, "items": [summary(p) for p in page]}

    @app.post("/products/lookup", dependencies=[Auth])
    async def products_lookup(req: ProductLookupRequest) -> dict[str, Any]:
        """Details for known ids, in the order asked. Unknown ids are reported, not an error."""
        rec = need_recommender()
        found = [rec.catalog.products[rec.catalog.row_of(i)] for i in req.ids if i in rec.catalog]
        return {
            "items": [summary(p) for p in found],
            "missing": [i for i in req.ids if i not in rec.catalog],
        }

    @app.get("/products/{product_id}", dependencies=[Auth])
    async def product_detail(product_id: str) -> dict[str, Any]:
        rec = need_recommender()
        if product_id not in rec.catalog:
            raise ApiError(404, f"unknown product id {product_id}", param="product_id")
        return summary(rec.catalog.products[rec.catalog.row_of(product_id)])

    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    async def web_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/similar/{product_id}", dependencies=[Auth])
    async def similar(product_id: str, k: Annotated[int, Query(ge=1, le=50)] = 7) -> dict[str, Any]:
        rec = need_recommender()
        try:
            result = await asyncio.to_thread(rec.recommend, product_id, None, k)
        except KeyError as exc:
            raise ApiError(404, str(exc.args[0]), "invalid_request_error", "product_id") from exc
        return result.model_dump()

    @app.post("/index/add", response_model=IndexAddResponse, dependencies=[Auth])
    async def index_add(req: IndexAddRequest) -> IndexAddResponse:
        st = state()
        rec = need_recommender()
        async with add_lock:
            vectors = await st.batcher.submit([p.to_passage_text() for p in req.products])
            try:
                size = await asyncio.to_thread(
                    rec.add_products, req.products, np.asarray(vectors, np.float32)
                )
            except ValueError as exc:
                raise ApiError(409, str(exc), "invalid_request_error", "products") from exc
        return IndexAddResponse(added=len(req.products), catalog_size=size, index=rec.index.name)

    @app.post("/v1/recommend", dependencies=[Auth])
    async def recommend(req: RecommendRequest) -> dict[str, Any]:
        rec = need_recommender()
        try:
            result = await asyncio.to_thread(rec.recommend, req.source_id, req.config, req.top_n)
        except KeyError as exc:
            raise ApiError(404, str(exc.args[0]), "invalid_request_error", "source_id") from exc
        return result.model_dump()

    return app
