from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from bitesmart_recsys.bench.runner import recall_at_k
from bitesmart_recsys.indexes import (
    AnyOf,
    Condition,
    Filter,
    IndexUnavailableError,
    backend_names,
    create_index,
    to_qdrant_filter,
)
from bitesmart_recsys.indexes.qdrant_index import QdrantIndex

FILTERS: dict[str, Filter | None] = {
    "none": None,
    "eq": Filter(must=(Condition("group", "eq", 3),)),
    "mixed": Filter(
        must=(Condition("nutriments.sugar", "lte", 30.0),),
        must_not=(Condition("tags", "eq", "b"),),
    ),
    "anyof": Filter(must=(AnyOf((Condition("group", "eq", 1), Condition("group", "eq", 2))),)),
    "empty_result": Filter(must=(Condition("group", "eq", 999),)),
}

# (backend, build kwargs, search params, minimum recall on every filter)
BACKENDS: list[tuple[str, dict[str, Any], dict[str, Any], float]] = [
    ("faiss_flat", {}, {}, 1.0),
    # In-search filtering costs HNSW recall when the filter is selective and aligned with
    # the clusters, even at a large ef. This is the effect the benchmark quantifies.
    ("faiss_hnsw", {"m": 32, "ef_construction": 200}, {"ef_search": 512}, 0.7),
    ("faiss_ivf", {"nlist": 16}, {"nprobe": 16}, 0.99),
    ("qdrant", {}, {}, 1.0),
    ("hnswlib", {"m": 32, "ef_construction": 200}, {"ef_search": 512}, 0.85),
]


@pytest.fixture(scope="module")
def exact(random_data: Any) -> Any:
    vectors, payloads, _ = random_data
    index = create_index("numpy_exact")
    index.build(vectors, payloads)
    return index


@pytest.mark.parametrize("filter_name", list(FILTERS))
@pytest.mark.parametrize(("backend", "build_kw", "search_kw", "min_recall"), BACKENDS)
def test_backend_matches_exact_search(
    backend: str,
    build_kw: dict[str, Any],
    search_kw: dict[str, Any],
    min_recall: float,
    filter_name: str,
    random_data: Any,
    exact: Any,
) -> None:
    vectors, payloads, queries = random_data
    try:
        index = create_index(backend, **build_kw)
    except IndexUnavailableError:
        pytest.skip(f"{backend} is not installed")
    index.build(vectors, payloads)
    index.set_search_params(**search_kw)
    flt = FILTERS[filter_name]

    ids, scores = index.search(queries, 10, flt)
    truth, _ = exact.search(queries, 10, flt)

    assert ids.shape == (len(queries), 10)
    mask = exact.allowed_mask(flt)
    returned = ids[ids >= 0]
    if mask is not None:  # a filter must never leak a non matching point
        assert mask[returned].all()
    if filter_name == "empty_result":
        assert (ids == -1).all()
        assert np.isneginf(scores).all()
    else:
        assert recall_at_k(ids, truth) >= min_recall
    index.close()


def test_exact_scores_sorted_and_padded(random_data: Any) -> None:
    vectors, payloads, queries = random_data
    index = create_index("numpy_exact")
    index.build(vectors[:5], payloads[:5])
    ids, scores = index.search(queries[:2], 8)  # k larger than n
    assert (ids[:, 5:] == -1).all()
    assert (np.diff(scores[:, :5], axis=1) <= 1e-6).all()


def test_build_validates_lengths(random_data: Any) -> None:
    vectors, payloads, _ = random_data
    with pytest.raises(ValueError, match="same length"):
        create_index("numpy_exact").build(vectors, payloads[:-1])


def test_registry_errors_and_unknown_params() -> None:
    assert {"numpy_exact", "faiss_hnsw", "qdrant", "hnswlib"} <= set(backend_names())
    with pytest.raises(ValueError, match="unknown index"):
        create_index("nope")
    with pytest.raises(TypeError):
        create_index("faiss_flat").set_search_params(ef_search=1)


def test_describe_and_memory(random_data: Any) -> None:
    vectors, payloads, _ = random_data
    hnsw = create_index("faiss_hnsw", m=16)
    hnsw.build(vectors, payloads)
    flat = create_index("faiss_flat")
    flat.build(vectors, payloads)
    assert hnsw.describe()["M"] == 16
    assert hnsw.memory_bytes() > flat.memory_bytes() >= vectors.nbytes


def test_qdrant_filter_translation() -> None:
    flt = Filter(
        must=(
            Condition("a", "eq", "x"),
            Condition("b", "any", ("p", "q")),
            Condition("c", "lte", 2.5),
            AnyOf((Condition("d", "eq", 1), Condition("d", "eq", 2))),
        ),
        must_not=(Condition("e", "gte", 1.0),),
    )
    q = to_qdrant_filter(flt)
    assert q is not None
    assert q.must is not None
    assert len(q.must) == 4
    assert q.must_not is not None
    assert len(q.must_not) == 1
    assert to_qdrant_filter(None) is None
    assert to_qdrant_filter(Filter()) is None


def test_qdrant_server_mode_creates_payload_indexes(random_data: Any) -> None:
    """The real server is mocked, we check the calls made against its client API."""
    vectors, payloads, queries = random_data
    client = MagicMock()
    client.collection_exists.return_value = True
    response = MagicMock()
    point = MagicMock(id=7, score=0.5)
    response.points = [point]
    client.query_points.return_value = response

    index = QdrantIndex(
        url="http://qdrant:6333", payload_schema={"group": "integer"}, client=client, m=24
    )
    index.build(vectors[:10], payloads[:10])
    client.delete_collection.assert_called_once()
    client.create_payload_index.assert_called_once_with(
        "bitesmart_bench", field_name="group", field_schema="integer"
    )
    ids, scores = index.search(queries[:1], 3, Filter(must=(Condition("group", "eq", 1),)))
    assert ids[0].tolist() == [7, -1, -1]
    assert scores[0, 0] == pytest.approx(0.5)
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["search_params"].hnsw_ef == 64
    assert index.describe()["mode"] == "server"


def test_qdrant_can_refuse_to_drop_an_existing_collection(random_data: Any) -> None:
    from qdrant_client import QdrantClient

    vectors, payloads, _ = random_data
    client = QdrantClient(":memory:")
    first = QdrantIndex(client=client, collection="keep_me", recreate=False)
    first.build(vectors[:20], payloads[:20])
    with pytest.raises(FileExistsError, match="keep_me"):
        QdrantIndex(client=client, collection="keep_me", recreate=False).build(
            vectors[:20], payloads[:20]
        )
    assert client.count("keep_me").count == 20  # the data is still there
    QdrantIndex(client=client, collection="keep_me").build(
        vectors[:5], payloads[:5]
    )  # default replaces
    assert client.count("keep_me").count == 5


def test_qdrant_payload_on_disk_option_reaches_the_server(random_data: Any) -> None:
    vectors, payloads, _ = random_data
    client = MagicMock()
    client.collection_exists.return_value = False
    QdrantIndex(url="http://q:6333", client=client, on_disk_payload=True).build(
        vectors[:5], payloads[:5]
    )
    assert client.create_collection.call_args.kwargs["on_disk_payload"] is True
    client.reset_mock()
    QdrantIndex(url="http://q:6333", client=client).build(vectors[:5], payloads[:5])
    assert client.create_collection.call_args.kwargs["on_disk_payload"] is False


def _collection_info(status: Any, indexed: int) -> MagicMock:
    return MagicMock(status=status, indexed_vectors_count=indexed)


def test_qdrant_waits_for_the_background_index(
    random_data: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qdrant_client.http import models as qm

    monkeypatch.setattr("bitesmart_recsys.indexes.qdrant_index.time.sleep", lambda _s: None)
    vectors, payloads, _ = random_data
    n = len(vectors)
    client = MagicMock()
    client.collection_exists.return_value = False
    client.get_collection.side_effect = [
        _collection_info(qm.CollectionStatus.YELLOW, 0),  # the optimizer is still working
        _collection_info(qm.CollectionStatus.GREEN, 0),  # one green is not enough
        _collection_info(qm.CollectionStatus.YELLOW, 0),
        _collection_info(qm.CollectionStatus.GREEN, n),
        _collection_info(qm.CollectionStatus.GREEN, n),
    ]
    index = QdrantIndex(url="http://q:6333", client=client, indexing_threshold_kb=1)
    index.build(vectors, payloads)
    assert client.get_collection.call_count == 5
    assert index.indexed_share == 1.0
    optimizers = client.create_collection.call_args.kwargs["optimizers_config"]
    assert optimizers.indexing_threshold == 1


def test_qdrant_refuses_to_benchmark_an_unindexed_collection(
    random_data: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qdrant_client.http import models as qm

    monkeypatch.setattr("bitesmart_recsys.indexes.qdrant_index.time.sleep", lambda _s: None)
    vectors, payloads, _ = random_data
    client = MagicMock()
    client.collection_exists.return_value = False
    client.get_collection.return_value = _collection_info(qm.CollectionStatus.GREEN, 10)
    index = QdrantIndex(url="http://q:6333", client=client, indexing_threshold_kb=1)
    with pytest.raises(RuntimeError, match="would measure a scan"):
        index.build(vectors, payloads)


def test_qdrant_times_out_if_the_index_never_finishes(
    random_data: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qdrant_client.http import models as qm

    monkeypatch.setattr("bitesmart_recsys.indexes.qdrant_index.time.sleep", lambda _s: None)
    vectors, payloads, _ = random_data
    client = MagicMock()
    client.collection_exists.return_value = False
    client.get_collection.return_value = _collection_info(qm.CollectionStatus.YELLOW, 0)
    index = QdrantIndex(url="http://q:6333", client=client, indexing_threshold_kb=1)
    ticks = iter(range(0, 100000, 1000))
    monkeypatch.setattr("bitesmart_recsys.indexes.qdrant_index.time.monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError):
        index.build(vectors, payloads)


def test_qdrant_server_client_gets_a_long_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    created: dict[str, Any] = {}

    def fake_client(**kwargs: Any) -> MagicMock:
        created.update(kwargs)
        return MagicMock()

    monkeypatch.setattr("bitesmart_recsys.indexes.qdrant_index.QdrantClient", fake_client)
    QdrantIndex(url="http://q:6333")
    assert created["url"] == "http://q:6333"
    assert created["timeout"] >= 300


def test_qdrant_wait_survives_a_few_dropped_connections(
    random_data: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qdrant_client.http import models as qm

    monkeypatch.setattr("bitesmart_recsys.indexes.qdrant_index.time.sleep", lambda _s: None)
    vectors, payloads, _ = random_data
    n = len(vectors)
    client = MagicMock()
    client.collection_exists.return_value = False
    client.get_collection.side_effect = [
        ConnectionError("dropped"),
        _collection_info(qm.CollectionStatus.GREEN, n),
        ConnectionError("dropped again"),  # resets the green count
        _collection_info(qm.CollectionStatus.GREEN, n),
        _collection_info(qm.CollectionStatus.GREEN, n),
    ]
    index = QdrantIndex(url="http://q:6333", client=client, indexing_threshold_kb=1)
    index.build(vectors, payloads)
    assert index.indexed_share == 1.0


def test_qdrant_wait_gives_up_after_repeated_failures(
    random_data: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("bitesmart_recsys.indexes.qdrant_index.time.sleep", lambda _s: None)
    vectors, payloads, _ = random_data
    client = MagicMock()
    client.collection_exists.return_value = False
    client.get_collection.side_effect = ConnectionError("server is gone")
    index = QdrantIndex(url="http://q:6333", client=client, indexing_threshold_kb=1)
    with pytest.raises(ConnectionError):
        index.build(vectors, payloads)
    assert client.get_collection.call_count == 6  # the first try plus five retries


def test_qdrant_segment_count_reaches_the_server(random_data: Any) -> None:
    """The indexing threshold is per segment, so small collections need a single segment."""
    vectors, payloads, _ = random_data
    client = MagicMock()
    client.collection_exists.return_value = False
    QdrantIndex(url="http://q:6333", client=client).build(vectors[:20], payloads[:20])
    default = client.create_collection.call_args.kwargs["optimizers_config"]
    assert default.default_segment_number is None  # the server default is kept
    client.reset_mock()
    QdrantIndex(url="http://q:6333", client=client, segments=1).build(vectors[:20], payloads[:20])
    one = client.create_collection.call_args.kwargs["optimizers_config"]
    assert one.default_segment_number == 1


def test_the_demo_catalog_and_demo_benchmark_use_one_qdrant_segment() -> None:
    from bitesmart_recsys.bench.runner import default_specs

    qdrant = next(s for s in default_specs("http://q:6333") if s.name == "qdrant")
    assert qdrant.build["segments"] == 1


def test_qdrant_does_not_wait_for_tiny_collections(random_data: Any) -> None:
    vectors, payloads, _ = random_data
    client = MagicMock()
    client.collection_exists.return_value = False
    QdrantIndex(url="http://q:6333", client=client).build(vectors[:20], payloads[:20])
    client.get_collection.assert_not_called()
