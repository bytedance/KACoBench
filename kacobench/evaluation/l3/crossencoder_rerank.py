# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Model-independent cross-encoder candidate preparation and trusted ranking metrics.

Preparation separates public query/document pairs from evaluator-owned qrels.
Canonicalization validates candidate scores; reduction computes nDCG, MAP and recall.
Checkpoint and dataset identity are owned by the formal reranking route.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


__all__ = [
    "CANDIDATE_TOP_K",
    "CrossEncoderRerankError",
    "WorkerPayloadError",
    "WorkerScoreError",
    "IdentifierContractError",
    "CandidatePoolContractError",
    "QrelsContractError",
    "MetricContractError",
    "WorkerPair",
    "TrustedState",
    "prepare_crossencoder_rerank",
    "canonicalize_worker_scores",
    "rank_doc_ids",
    "dcg_at_k",
    "ndcg_at_k",
    "average_precision_at_k",
    "recall_at_k",
    "trusted_reduce_crossencoder_rerank",
]


CANDIDATE_TOP_K = 100


class CrossEncoderRerankError(Exception):
    """Base class for every strict family-contract failure."""


class WorkerPayloadError(CrossEncoderRerankError):
    """A gold-free worker pair payload is malformed."""


class WorkerScoreError(CrossEncoderRerankError):
    """Worker scores violate the exact tensor/canonical protocol."""


class IdentifierContractError(CrossEncoderRerankError):
    """A query, document or pair identifier is invalid or duplicated."""


class CandidatePoolContractError(CrossEncoderRerankError):
    """Frozen per-query candidate pools are incomplete or inconsistent."""


class QrelsContractError(CrossEncoderRerankError):
    """Trusted binary/graded qrels are malformed or reference another universe."""


class MetricContractError(CrossEncoderRerankError):
    """A ranking or metric input cannot satisfy the fixed metric contract."""


def _strict_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int:
        raise IdentifierContractError(f"{name} must be an exact int")
    if value < minimum:
        raise IdentifierContractError(f"{name} must be >= {minimum}")
    return value


def _canonical_id(value: Any, name: str) -> str:
    if type(value) is not str:
        raise IdentifierContractError(f"{name} must be an exact string")
    if not value or value != value.strip():
        raise IdentifierContractError(
            f"{name} must be non-empty with no surrounding whitespace"
        )
    if unicodedata.normalize("NFC", value) != value:
        raise IdentifierContractError(f"{name} must use NFC-normalized Unicode")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise IdentifierContractError(f"{name} contains an ASCII control character")
    return value


def _canonical_id_sequence(
    values: Any,
    name: str,
    *,
    require_nonempty: bool = True,
) -> tuple[str, ...]:
    if type(values) not in (list, tuple):
        raise IdentifierContractError(f"{name} must be an exact list/tuple")
    result = tuple(
        _canonical_id(value, f"{name}[{index}]") for index, value in enumerate(values)
    )
    if require_nonempty and not result:
        raise IdentifierContractError(f"{name} cannot be empty")
    if len(set(result)) != len(result):
        raise IdentifierContractError(f"{name} contains duplicate ids")
    return result


def _strict_text(value: Any, name: str) -> str:
    if type(value) is not str:
        raise WorkerPayloadError(f"{name} must be an exact string")
    if not value.strip():
        raise WorkerPayloadError(f"{name} must be non-empty")
    return value


def _strict_score(value: Any, name: str) -> float:
    if type(value) is not float:
        raise WorkerScoreError(f"{name} must be an exact built-in float")
    if not math.isfinite(value):
        raise WorkerScoreError(f"{name} must be finite")
    return value


def _strict_grade(value: Any, name: str) -> int:
    if type(value) is not int:
        raise QrelsContractError(f"{name} must be an exact non-negative integer grade")
    if value < 0:
        raise QrelsContractError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class WorkerPair:
    """Gold-free input for one cross-encoder query-document score."""

    pair_id: int
    query_text: str
    document_text: str

    def __post_init__(self) -> None:
        try:
            _strict_int(self.pair_id, "pair_id")
        except IdentifierContractError as exc:
            raise WorkerPayloadError(str(exc)) from exc
        _strict_text(self.query_text, "query_text")
        _strict_text(self.document_text, "document_text")


@dataclass(frozen=True)
class _TrustedQuery:
    query_id: str
    candidate_doc_ids: tuple[str, ...]
    pair_ids: tuple[int, ...]
    qrels: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class TrustedState:
    """Identifier/qrels state that must never enter the candidate worker."""

    queries: tuple[_TrustedQuery, ...] = field(repr=False)
    candidate_top_k: int
    total_pairs: int

    def __post_init__(self) -> None:
        _validate_trusted_state(self)


def _validate_trusted_state(state: Any) -> TrustedState:
    if type(state) is not TrustedState:
        raise TypeError("state must be exactly TrustedState")
    if type(state.queries) is not tuple or not state.queries:
        raise CandidatePoolContractError(
            "trusted queries must be a non-empty exact tuple"
        )
    try:
        top_k = _strict_int(state.candidate_top_k, "state.candidate_top_k", minimum=1)
        total_pairs = _strict_int(state.total_pairs, "state.total_pairs", minimum=1)
    except IdentifierContractError as exc:
        raise CandidatePoolContractError(str(exc)) from exc
    if total_pairs != len(state.queries) * top_k:
        raise CandidatePoolContractError(
            "trusted total_pairs does not equal query_count * candidate_top_k"
        )

    query_ids: list[str] = []
    all_pair_ids: list[int] = []
    for query_index, query in enumerate(state.queries):
        if type(query) is not _TrustedQuery:
            raise TypeError(f"state.queries[{query_index}] has an invalid type")
        query_id = _canonical_id(query.query_id, f"state query {query_index} id")
        query_ids.append(query_id)
        candidate_ids = _canonical_id_sequence(
            query.candidate_doc_ids,
            f"state query {query_id!r} candidate ids",
        )
        if len(candidate_ids) != top_k:
            raise CandidatePoolContractError(
                f"state query {query_id!r} does not contain exactly top_k candidates"
            )
        if type(query.pair_ids) is not tuple or len(query.pair_ids) != top_k:
            raise CandidatePoolContractError(
                f"state query {query_id!r} pair ids must be an exact top_k tuple"
            )
        pair_ids: list[int] = []
        for pair_index, pair_id in enumerate(query.pair_ids):
            try:
                pair_ids.append(
                    _strict_int(
                        pair_id,
                        f"state query {query_id!r} pair_ids[{pair_index}]",
                    )
                )
            except IdentifierContractError as exc:
                raise CandidatePoolContractError(str(exc)) from exc
        if len(set(pair_ids)) != len(pair_ids):
            raise CandidatePoolContractError(
                f"state query {query_id!r} contains duplicate pair ids"
            )
        all_pair_ids.extend(pair_ids)

        if type(query.qrels) is not tuple or not query.qrels:
            raise QrelsContractError(
                f"state query {query_id!r} qrels must be a non-empty exact tuple"
            )
        qrel_ids: list[str] = []
        positive_count = 0
        for qrel_index, item in enumerate(query.qrels):
            if type(item) is not tuple or len(item) != 2:
                raise QrelsContractError(
                    f"state query {query_id!r} qrels[{qrel_index}] must be an exact pair"
                )
            try:
                doc_id = _canonical_id(
                    item[0],
                    f"state query {query_id!r} qrel doc {qrel_index}",
                )
            except IdentifierContractError as exc:
                raise QrelsContractError(str(exc)) from exc
            grade = _strict_grade(
                item[1],
                f"state query {query_id!r} qrel grade for {doc_id!r}",
            )
            qrel_ids.append(doc_id)
            positive_count += int(grade > 0)
        if len(set(qrel_ids)) != len(qrel_ids):
            raise QrelsContractError(f"state query {query_id!r} has duplicate qrel ids")
        if not set(qrel_ids).issubset(candidate_ids):
            raise QrelsContractError(
                f"state query {query_id!r} qrels reference docs outside its candidate pool"
            )
        if positive_count == 0:
            raise QrelsContractError(
                f"state query {query_id!r} must have at least one positive qrel"
            )

    if len(set(query_ids)) != len(query_ids):
        raise IdentifierContractError("trusted state contains duplicate query ids")
    if len(set(all_pair_ids)) != len(all_pair_ids):
        raise CandidatePoolContractError("trusted state contains duplicate pair ids")
    if sorted(all_pair_ids) != list(range(total_pairs)):
        raise CandidatePoolContractError(
            "trusted pair ids must cover the exact contiguous [0,total_pairs) universe"
        )
    return state


def _mapping_ids(value: Any, name: str) -> tuple[str, ...]:
    if type(value) is not dict:
        raise IdentifierContractError(f"{name} must be an exact built-in dict")
    return _canonical_id_sequence(list(value.keys()), f"{name} keys")


def prepare_crossencoder_rerank(
    *,
    queries: Mapping[str, str],
    documents: Mapping[str, str],
    candidate_pools: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    candidate_top_k: int,
) -> tuple[tuple[WorkerPair, ...], TrustedState]:
    """Trusted split into exact gold-free pairs and qrels-bearing state."""

    try:
        top_k = _strict_int(candidate_top_k, "candidate_top_k", minimum=1)
    except IdentifierContractError as exc:
        raise CandidatePoolContractError(str(exc)) from exc

    query_ids = _mapping_ids(queries, "queries")
    document_ids = _mapping_ids(documents, "documents")
    try:
        pool_query_ids = _mapping_ids(candidate_pools, "candidate_pools")
    except IdentifierContractError as exc:
        raise CandidatePoolContractError(str(exc)) from exc
    try:
        qrel_query_ids = _mapping_ids(qrels, "qrels")
    except IdentifierContractError as exc:
        raise QrelsContractError(str(exc)) from exc
    if set(pool_query_ids) != set(query_ids):
        raise CandidatePoolContractError(
            "candidate_pools query universe must equal queries exactly"
        )
    if set(qrel_query_ids) != set(query_ids):
        raise QrelsContractError("qrels query universe must equal queries exactly")

    checked_queries = {
        query_id: _strict_text(queries[query_id], f"queries[{query_id!r}]")
        for query_id in query_ids
    }
    checked_documents = {
        doc_id: _strict_text(documents[doc_id], f"documents[{doc_id!r}]")
        for doc_id in document_ids
    }
    document_set = set(document_ids)
    checked_pools: dict[str, tuple[str, ...]] = {}
    checked_qrels: dict[str, tuple[tuple[str, int], ...]] = {}
    used_documents: set[str] = set()

    # The built-in dict's insertion order is the frozen carrier order.  Opaque
    # query identifiers have no sortable semantics, so sorting them would
    # silently reassign pair IDs and detach worker rows from evaluator rows.
    for query_id in query_ids:
        try:
            candidate_ids = _canonical_id_sequence(
                candidate_pools[query_id],
                f"candidate_pools[{query_id!r}]",
            )
        except IdentifierContractError as exc:
            raise CandidatePoolContractError(str(exc)) from exc
        if len(candidate_ids) != top_k:
            raise CandidatePoolContractError(
                f"candidate_pools[{query_id!r}] must contain exactly {top_k} ids"
            )
        missing_documents = sorted(set(candidate_ids) - document_set)
        if missing_documents:
            raise CandidatePoolContractError(
                f"candidate_pools[{query_id!r}] references missing documents "
                f"{missing_documents}"
            )
        checked_pools[query_id] = candidate_ids
        used_documents.update(candidate_ids)

        raw_qrels = qrels[query_id]
        if type(raw_qrels) is not dict:
            raise QrelsContractError(
                f"qrels[{query_id!r}] must be an exact built-in dict"
            )
        try:
            qrel_doc_ids = _canonical_id_sequence(
                list(raw_qrels.keys()),
                f"qrels[{query_id!r}] doc ids",
            )
        except IdentifierContractError as exc:
            raise QrelsContractError(str(exc)) from exc
        if not set(qrel_doc_ids).issubset(candidate_ids):
            raise QrelsContractError(
                f"qrels[{query_id!r}] references docs outside the frozen candidate pool"
            )
        qrel_items: list[tuple[str, int]] = []
        positives = 0
        for doc_id in sorted(qrel_doc_ids):
            grade = _strict_grade(
                raw_qrels[doc_id],
                f"qrels[{query_id!r}][{doc_id!r}]",
            )
            qrel_items.append((doc_id, grade))
            positives += int(grade > 0)
        if positives == 0:
            raise QrelsContractError(
                f"qrels[{query_id!r}] must contain at least one positive grade"
            )
        checked_qrels[query_id] = tuple(qrel_items)

    if used_documents != document_set:
        raise CandidatePoolContractError(
            "documents universe must equal the union of frozen candidate-pool ids"
        )

    worker_pairs: list[WorkerPair] = []
    trusted_queries: list[_TrustedQuery] = []
    for query_id in query_ids:
        pair_ids: list[int] = []
        for doc_id in checked_pools[query_id]:
            pair_id = len(worker_pairs)
            worker_pairs.append(
                WorkerPair(
                    pair_id,
                    checked_queries[query_id],
                    checked_documents[doc_id],
                )
            )
            pair_ids.append(pair_id)
        trusted_queries.append(
            _TrustedQuery(
                query_id,
                checked_pools[query_id],
                tuple(pair_ids),
                checked_qrels[query_id],
            )
        )

    state = TrustedState(tuple(trusted_queries), top_k, len(worker_pairs))
    return tuple(worker_pairs), state


def _validate_worker_pairs(pairs: Any) -> tuple[WorkerPair, ...]:
    if type(pairs) is not tuple or not pairs:
        raise WorkerPayloadError("pairs must be a non-empty exact tuple")
    pair_ids: list[int] = []
    for index, pair in enumerate(pairs):
        if type(pair) is not WorkerPair:
            raise WorkerPayloadError(f"pairs[{index}] must be exactly WorkerPair")
        WorkerPair.__post_init__(pair)
        pair_ids.append(pair.pair_id)
    if len(set(pair_ids)) != len(pair_ids):
        raise WorkerPayloadError("pairs contain duplicate pair ids")
    return pairs


def _tensor_score_values(value: Any, expected_count: int) -> tuple[float, ...]:
    try:
        import torch
    except (
        Exception
    ) as exc:  # pragma: no cover - environment-specific dependency failure
        raise WorkerScoreError(
            "torch is required for tensor score canonicalization"
        ) from exc

    if type(value) is not torch.Tensor:
        raise WorkerScoreError("scores must be an exact torch.Tensor")
    if value.layout is not torch.strided or bool(getattr(value, "is_nested", False)):
        raise WorkerScoreError(
            "score tensor must use a non-nested dense strided layout"
        )
    if value.device.type == "meta":
        raise WorkerScoreError("score tensor cannot use the meta device")
    if not value.is_floating_point() or value.is_complex():
        raise WorkerScoreError("score tensor must have a real floating dtype")
    if value.dim() != 1 or int(value.shape[0]) != expected_count:
        raise WorkerScoreError(f"score tensor must have exact shape [{expected_count}]")
    try:
        if not bool(torch.isfinite(value).all()):
            raise WorkerScoreError("score tensor contains NaN or infinity")
        canonical = value.detach().to(device="cpu", dtype=torch.float64).contiguous()
        if not bool(torch.isfinite(canonical).all()):
            raise WorkerScoreError("canonical score tensor contains NaN or infinity")
        raw = canonical.tolist()
    except WorkerScoreError:
        raise
    except Exception as exc:
        raise WorkerScoreError(f"could not canonicalize score tensor: {exc}") from exc
    return tuple(
        _strict_score(item, f"scores[{index}]") for index, item in enumerate(raw)
    )


def canonicalize_worker_scores(
    pairs: tuple[WorkerPair, ...],
    scores: Any,
) -> tuple[tuple[int, float], ...]:
    """Worker-side exact score canonicalizer with no trusted-state parameter."""

    checked_pairs = _validate_worker_pairs(pairs)
    pair_ids = tuple(pair.pair_id for pair in checked_pairs)
    values = _tensor_score_values(scores, len(checked_pairs))
    return tuple((pair_id, score) for pair_id, score in zip(pair_ids, values))


def _require_positive_k(k: Any) -> int:
    if type(k) is not int or k <= 0:
        raise MetricContractError("metric cutoff must be a positive exact int")
    return k


def rank_doc_ids(scores: Mapping[str, float]) -> list[str]:
    """Rank finite scores descending with ascending canonical doc-id ties."""

    if type(scores) is not dict or not scores:
        raise MetricContractError("scores must be a non-empty exact built-in dict")
    doc_ids = _canonical_id_sequence(list(scores.keys()), "score doc ids")
    checked: dict[str, float] = {}
    for doc_id in doc_ids:
        try:
            checked[doc_id] = _strict_score(scores[doc_id], f"score[{doc_id!r}]")
        except WorkerScoreError as exc:
            raise MetricContractError(str(exc)) from exc
    return sorted(doc_ids, key=lambda doc_id: (-checked[doc_id], doc_id))


def _checked_relevances(values: Any) -> tuple[int, ...]:
    if type(values) not in (list, tuple):
        raise MetricContractError("relevances must be an exact list/tuple")
    result: list[int] = []
    for index, value in enumerate(values):
        try:
            result.append(_strict_grade(value, f"relevances[{index}]"))
        except QrelsContractError as exc:
            raise MetricContractError(str(exc)) from exc
    return tuple(result)


def _gain(grade: int) -> float:
    try:
        gain = math.pow(2.0, grade) - 1.0
    except OverflowError as exc:
        raise MetricContractError(
            "relevance grade overflowed exponential gain"
        ) from exc
    if not math.isfinite(gain):
        raise MetricContractError("relevance grade produced non-finite gain")
    return gain


def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    cutoff = _require_positive_k(k)
    checked = _checked_relevances(relevances)
    terms = [
        _gain(grade) / math.log2(rank + 1)
        for rank, grade in enumerate(checked[:cutoff], start=1)
    ]
    try:
        value = math.fsum(terms)
    except OverflowError as exc:
        raise MetricContractError("DCG accumulation overflowed") from exc
    if not math.isfinite(value):
        raise MetricContractError("DCG is non-finite")
    return value


def _validated_metric_qrels(qrels: Any, ranked: tuple[str, ...]) -> dict[str, int]:
    if type(qrels) is not dict:
        raise MetricContractError("metric qrels must be an exact built-in dict")
    qrel_ids = _canonical_id_sequence(list(qrels.keys()), "metric qrel doc ids")
    if not set(qrel_ids).issubset(ranked):
        raise MetricContractError(
            "metric qrels reference docs outside the ranking universe"
        )
    checked: dict[str, int] = {}
    for doc_id in qrel_ids:
        try:
            checked[doc_id] = _strict_grade(qrels[doc_id], f"metric qrel[{doc_id!r}]")
        except QrelsContractError as exc:
            raise MetricContractError(str(exc)) from exc
    return checked


def ndcg_at_k(
    ranked_doc_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int,
) -> float:
    cutoff = _require_positive_k(k)
    ranked = _canonical_id_sequence(ranked_doc_ids, "ranked doc ids")
    grades = _validated_metric_qrels(qrels, ranked)
    actual = dcg_at_k([grades.get(doc_id, 0) for doc_id in ranked], cutoff)
    ideal = dcg_at_k(sorted(grades.values(), reverse=True), cutoff)
    if ideal == 0.0:
        return 0.0
    value = actual / ideal
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise MetricContractError("nDCG must be finite in [0,1]")
    return value


def average_precision_at_k(
    ranked_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
    k: int,
) -> float:
    cutoff = _require_positive_k(k)
    ranked = _canonical_id_sequence(ranked_doc_ids, "ranked doc ids")
    relevant = _canonical_id_sequence(
        relevant_doc_ids,
        "relevant doc ids",
        require_nonempty=False,
    )
    if not set(relevant).issubset(ranked):
        raise MetricContractError("relevant ids must be inside the ranking universe")
    if not relevant:
        return 0.0
    relevant_set = set(relevant)
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked[:cutoff], start=1):
        if doc_id in relevant_set:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant), cutoff)


def recall_at_k(
    ranked_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
    k: int,
) -> float:
    cutoff = _require_positive_k(k)
    ranked = _canonical_id_sequence(ranked_doc_ids, "ranked doc ids")
    relevant = _canonical_id_sequence(
        relevant_doc_ids,
        "relevant doc ids",
        require_nonempty=False,
    )
    if not set(relevant).issubset(ranked):
        raise MetricContractError("relevant ids must be inside the ranking universe")
    if not relevant:
        return 0.0
    relevant_set = set(relevant)
    return sum(doc_id in relevant_set for doc_id in ranked[:cutoff]) / len(relevant)


def _validated_canonical_scores(
    state: TrustedState,
    scores: Any,
) -> dict[int, float]:
    if type(scores) is not tuple or not scores:
        raise WorkerScoreError("canonical scores must be a non-empty exact tuple")
    values: dict[int, float] = {}
    for index, row in enumerate(scores):
        if type(row) is not tuple or len(row) != 2:
            raise WorkerScoreError(
                f"canonical scores[{index}] must be an exact (pair_id, score) tuple"
            )
        try:
            pair_id = _strict_int(row[0], f"canonical scores[{index}] pair_id")
        except IdentifierContractError as exc:
            raise WorkerScoreError(str(exc)) from exc
        score = _strict_score(row[1], f"canonical scores[{index}] score")
        if pair_id in values:
            raise WorkerScoreError(f"duplicate canonical score for pair_id {pair_id}")
        values[pair_id] = score
    expected = set(range(state.total_pairs))
    actual = set(values)
    if actual != expected:
        raise WorkerScoreError(
            "canonical score pair-id universe mismatch: "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    return values


def trusted_reduce_crossencoder_rerank(
    state: TrustedState,
    scores: tuple[tuple[int, float], ...],
) -> dict[str, Any]:
    """Trusted aggregate-only reducer; never invokes worker or candidate code."""

    # TrustedState validates itself once, in __post_init__ (it is frozen).
    values = _validated_canonical_scores(state, scores)
    metric_rows: list[dict[str, float]] = []
    for query in state.queries:
        score_map = {
            doc_id: values[pair_id]
            for doc_id, pair_id in zip(query.candidate_doc_ids, query.pair_ids)
        }
        ranked = rank_doc_ids(score_map)
        qrel_map = dict(query.qrels)
        relevant = [doc_id for doc_id, grade in query.qrels if grade > 0]
        metric_rows.append(
            {
                "ndcg@10": ndcg_at_k(ranked, qrel_map, 10),
                "map@100": average_precision_at_k(ranked, relevant, 100),
                "recall@100": recall_at_k(ranked, relevant, 100),
            }
        )

    metrics = {
        key: math.fsum(row[key] for row in metric_rows) / len(metric_rows)
        for key in ("ndcg@10", "map@100", "recall@100")
    }
    for key, value in metrics.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise MetricContractError(f"aggregate {key} must be finite in [0,1]")
    return {
        "metrics": metrics,
        "headline": metrics["ndcg@10"],
    }
