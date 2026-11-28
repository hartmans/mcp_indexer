"""Candidate discovery, reranking, and preparation of search results.

Hits are detached values. Database sessions never span source calls or model
inference, and response objects are hydrated after summary writes finish.

The session is a long-running candidate pipeline: each advance runs a round
(native admission -> doc-summary convergence -> re-query -> vector -> rerank)
that grows the hits heap, then draws a page from it. The hits heap is the
master candidate set ordered by vector distance; the rerank overlay is the
subset carrying rerank scores.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
from dataclasses import dataclass, replace
from typing import Any, TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from .models import Document, DocumentChunk
from .retrieval import fetch_chunk
from .search_state import (
    Candidate, InvalidSearchCursor, PageWork, SearchAdvanceError, SearchSession,
)

if TYPE_CHECKING:
    from .indexer import Indexer
    from .plugins.base import DocumentSource

logger = logging.getLogger(__name__)

LOOSE_SIGNAL_WARNING = (
    "Document order is a loose signal of priority; the agent should consider "
    "ordering results based on its needs."
)


def set_debug_search(enabled: bool = True) -> None:
    """Enable or disable per-hit search score diagnostics.

    The diagnostics are logged by this module at DEBUG level; they stay
    quiet at the default logging level and appear once the effective level
    of this logger reaches DEBUG (for example, the search client's
    ``--debug-search`` argument).
    """
    logger.setLevel(logging.DEBUG if enabled else logging.INFO)


@dataclass
class DocumentHit:
    document_id: str
    score: float
    summary: str | None = None


@dataclass
class ChunkHit:
    document_id: str
    chunk_metadata: dict[str, Any]
    score: float
    chunk_id: str | None = None
    # Char span of this chunk within its semantic chunk's decoded text.
    # Required for embedding-scope fetches; the dedup rule compares spans
    # (containment) for hits sharing a metadata dict.
    embedding_offset: int | None = None
    embedding_length: int | None = None


SearchHit = DocumentHit | ChunkHit


@dataclass(frozen=True)
class NativeSearchBatch:
    """Native hits and source-owned continuation positions.

    Positions start at zero and count source traversal, not necessarily hits.
    Every batch, including an empty one, advances an enabled position without
    decreasing either position. Disabled types retain their positions. Return
    final hits in a batch before returning None to signal combined exhaustion.
    Hits are ordered documents first, then chunks; limits apply per type.
    Exceptions signal discovery failure, never exhaustion.
    """

    hits: list[SearchHit]
    document_offset: int
    chunk_offset: int


@dataclass(frozen=True)
class SearchResult:
    results: list[tuple[Document, list[DocumentChunk]]]
    resume_cursor: str | None
    warnings: tuple[str, ...] = ()


@dataclass
class VectorSearchBatch:
    documents: list[SearchHit] | Exception
    chunks: list[SearchHit] | Exception


async def _distance_hits(
    collection, vector, model, count, offset, threshold,
    *, exclude: set[str] | None = None, scope_docs: set[str] | None = None,
):
    """Fetch one type's hits ordered by vector distance.

    With ``scope_docs`` set, the query is scoped to those documents (the
    re-query over newly indexed documents): every matching row is returned,
    with no offset or limit. Otherwise the query spans the collection,
    optionally excluding ``exclude`` (session-indexed documents) and
    paginated by offset/count.
    """
    if scope_docs is not None:
        if not scope_docs:
            return []
    elif count == 0:
        return []
    distance = model.embedding.cosine_distance(vector)
    columns = (
        (Document.document_id, Document.summary, distance.label("distance"))
        if model is Document else
        (DocumentChunk.document_id, DocumentChunk.chunk_id,
         DocumentChunk.metadata_str,
         DocumentChunk.embedding_offset, DocumentChunk.embedding_length,
         distance.label("distance"))
    )
    if scope_docs is not None:
        statement = select(*columns).where(
            model.document_id.in_(scope_docs), distance <= threshold,
        )
    else:
        statement = select(*columns).where(
            model.collection_id == collection.id, distance <= threshold,
        )
        if exclude:
            statement = statement.where(model.document_id.not_in(exclude))
    if model is Document:
        statement = statement.where(Document.summary != "")
    statement = statement.order_by(distance, model.document_id)
    if model is DocumentChunk:
        statement = statement.order_by(DocumentChunk.chunk_id)
    if scope_docs is None:
        statement = statement.limit(count).offset(offset)
    async with collection.context.get_session() as db:
        rows = (await db.execute(statement)).mappings().all()
    hits = []
    for row in rows:
        if model is Document:
            hit = DocumentHit(row["document_id"], -row["distance"], row["summary"])
        else:
            from .models import deserialize_metadata
            hit = ChunkHit(row["document_id"], deserialize_metadata(row["metadata_str"]),
                           -row["distance"], row["chunk_id"],
                           row["embedding_offset"], row["embedding_length"])
        logger.debug("vector hit for %s: %s cosine_distance=%.4f",
                     collection.id, hit.document_id, row["distance"])
        hits.append(hit)
    return hits


async def vector_search_batch(
    collection, vector, document_limit, chunk_limit, min_cosine_distance,
    *, document_offset=0, chunk_offset=0, exclude: set[str] | None = None,
) -> VectorSearchBatch:
    async def discover(model, count, offset):
        try:
            return await _distance_hits(
                collection, vector, model, count, offset, min_cosine_distance,
                exclude=exclude,
            )
        except Exception as exc:
            logger.exception("Vector search failed for %s (%s)", collection.id, model.__name__)
            return exc
    documents, chunks = await asyncio.gather(
        discover(Document, document_limit, document_offset),
        discover(DocumentChunk, chunk_limit, chunk_offset),
    )
    return VectorSearchBatch(documents, chunks)


async def vector_search_hits(
    collection: DocumentSource, query: str, document_limit: int, chunk_limit: int,
    min_cosine_distance: float, *, document_offset: int = 0, chunk_offset: int = 0,
) -> list[SearchHit]:
    """Convenience discovery API; orchestration uses per-type error outcomes.

    Keep the configured ANN/HNSW query path. Offsets count raw candidates before
    higher-level suppression; an empty stream does not imply exhaustive recall.
    """
    vector = await collection.context.embedding.query(query)
    batch = await vector_search_batch(
        collection, vector, document_limit, chunk_limit, min_cosine_distance,
        document_offset=document_offset, chunk_offset=chunk_offset,
    )
    return [hit for outcome in (batch.documents, batch.chunks)
            if not isinstance(outcome, Exception) for hit in outcome]


async def _document_summary(indexer: Indexer, source: DocumentSource, document_id: str) -> str:
    async def read():
        async with indexer.context.get_session() as session:
            return (await session.execute(select(Document.summary).where(
                Document.collection_id == source.id,
                Document.document_id == document_id,
            ))).scalar_one_or_none()

    summary = await read()
    if not summary:
        # Bring the document's summary tree to summarized state: indexing it,
        # converging its children's subtrees bottom-up, summarizing its own
        # chunks (the generic span fallback), and its document summary (which
        # incorporates the source's own summary interface and child
        # summaries).
        await indexer.summarize_results(source.id, [document_id])
        summary = await read()
    if not summary:
        raise ValueError(f"No summary available for {document_id}")
    return summary


async def _prepare_hit(indexer, collection, hit):
    if isinstance(hit, DocumentHit):
        text = hit.summary or await _document_summary(indexer, collection, hit.document_id)
        return replace(hit, summary=text), text
    if hit.chunk_id is not None:
        return hit, await fetch_chunk(collection, hit.chunk_id, scope="embedding")
    # A metadata-only hit has no stored row: acquire the handle through the
    # source cache and slice the requested embedding span from the semantic
    # text. Indexing the candidate is not required to rerank it.
    handle = await collection.fetch_document(hit.document_id)
    semantic_text = await handle.fetch_chunk(hit.chunk_metadata)
    offset, length = hit.embedding_offset, hit.embedding_length
    if offset is None or length is None:
        raise ValueError("Embedding-scope fetch requires offset and length")
    return hit, semantic_text[offset:offset + length]


async def _score_texts(reranker, query, texts):
    try:
        ranking = await reranker.score(query, texts, top_n=None)
        scores = {}
        for index, score in ranking:
            if type(index) is not int or not 0 <= index < len(texts) or index in scores:
                raise ValueError("Invalid reranker indices")
            if not math.isfinite(score):
                raise ValueError("Nonfinite reranker score")
            scores[index] = float(score)
        if len(scores) != len(texts):
            raise ValueError("Reranker omitted candidate scores")
        return scores
    except Exception as exc:
        raise SearchAdvanceError("Reranking failed; retry the same cursor") from exc


async def rerank(
    indexer: Indexer, collection: DocumentSource, hits: list[SearchHit],
    rerank_query: str, hit_limit: int, min_rerank_score: float,
) -> list[SearchHit]:
    """Standalone scoring helper. Resumable search retains scores separately."""
    unique = {}
    for hit in hits:
        key = _hit_key(hit)
        # Drop duplicates per the span-containment rule; distinct spans
        # under the same metadata are kept separately, disambiguated by span.
        if _duplicate_in_group(unique.items(), key, hit):
            continue
        if isinstance(hit, ChunkHit):
            key = (key, hit.embedding_offset, hit.embedding_length)
        unique[key] = hit
    outcomes = await asyncio.gather(*(
        _prepare_hit(indexer, collection, hit) for hit in unique.values()
    ), return_exceptions=True)
    prepared = []
    for outcome in outcomes:
        if isinstance(outcome, asyncio.CancelledError):
            raise outcome
        if isinstance(outcome, BaseException):
            logger.error("Could not prepare reranker hit: %s", outcome)
        else:
            prepared.append(outcome)
    if not prepared:
        return []
    scores = await _score_texts(collection.reranker, rerank_query, [text for _, text in prepared])
    ranked = []
    for index, (hit, _) in enumerate(prepared):
        score = scores[index]
        logger.debug("reranked %s: rerank_score=%.4f", hit.document_id, score)
        if score >= min_rerank_score:
            ranked.append(replace(hit, score=score))
    return sorted(ranked, key=lambda hit: -hit.score)[:hit_limit]


async def assemble_hits(
    indexer: Indexer, collection: DocumentSource, hits: list[SearchHit],
) -> list[tuple[Document, list[DocumentChunk]]]:
    """Persist and summarize selected documents; hydrate in fresh sessions.

    Chunk entries appear with a null summary when their span summary has not
    yet landed (the background summarize_chunks work); fetch_chunk and later
    pages read current state, so summaries self-heal.
    """
    grouped: dict[str, list[ChunkHit]] = {}
    for hit in hits:
        chunks = grouped.setdefault(hit.document_id, [])
        if isinstance(hit, ChunkHit):
            chunks.append(hit)
    async def assemble_document(
        document_id: str, chunk_hits: list[ChunkHit],
    ) -> tuple[Document, list[DocumentChunk]]:
        # A chunk hit needs the document's summary tree available for its
        # span; converge the document's summary tree (which also lands the
        # document summary). A bare document hit needs only the document
        # summary.
        if chunk_hits:
            await indexer.summarize_results(collection.id, [document_id])
        else:
            await _document_summary(indexer, collection, document_id)
        async with indexer.context.get_session() as session:
            document = (await session.execute(
                select(Document).where(
                    Document.collection_id == collection.id,
                    Document.document_id == document_id,
                ).options(selectinload(Document.chunks).selectinload(DocumentChunk.summary))
            )).scalar_one()
        if not document.summary:
            raise ValueError(f"Missing document summary for {document_id}")
        selected = []
        seen = set()
        for hit in chunk_hits:
            # Match on chunk_id first (stable identity); fall back to the
            # char span, which uniquely identifies a chunk within its
            # semantic chunk now that all rows share one metadata dict.
            chunk = next((chunk for chunk in document.chunks if (
                chunk.chunk_id == hit.chunk_id if hit.chunk_id is not None
                else (chunk.embedding_offset == hit.embedding_offset
                      and chunk.embedding_length == hit.embedding_length)
            )), None)
            if chunk is None:
                logger.warning("Missing chunk for %s: %s", document_id, hit)
                continue
            # Include the chunk even without a span summary (null summary);
            # the background summarize_chunks work lands it off the critical
            # path and fetches read current state.
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                selected.append(chunk)
        return document, selected

    outcomes = await asyncio.gather(*(
        assemble_document(document_id, chunk_hits)
        for document_id, chunk_hits in grouped.items()
    ), return_exceptions=True)
    results = []
    for document_id, outcome in zip(grouped, outcomes, strict=True):
        if isinstance(outcome, asyncio.CancelledError):
            raise outcome
        if isinstance(outcome, BaseException):
            logger.error("Could not assemble search result %s: %s", document_id, outcome)
        else:
            results.append(outcome)
    return results


def _hit_key(hit: SearchHit) -> tuple:
    if isinstance(hit, DocumentHit):
        return ("document", hit.document_id)
    if not isinstance(hit, ChunkHit) or not isinstance(hit.chunk_metadata, dict):
        raise ValueError("Invalid search hit")
    metadata = json.dumps(hit.chunk_metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return ("chunk", hit.document_id, metadata)


def _spans_overlap_contained(a: ChunkHit, b: ChunkHit) -> bool:
    """True if one hit's char span contains the other's (the dedup rule).

    Called only for hits that already share the same document and metadata
    dict. A spanless hit duplicates only another spanless hit; a spanned
    hit duplicates any kept span that contains it (or that it contains).
    """
    if a.embedding_offset is None or a.embedding_length is None:
        return b.embedding_offset is None and b.embedding_length is None
    if b.embedding_offset is None or b.embedding_length is None:
        return False
    a_start, a_end = a.embedding_offset, a.embedding_offset + a.embedding_length
    b_start, b_end = b.embedding_offset, b.embedding_offset + b.embedding_length
    return a_start <= b_start and b_end <= a_end or b_start <= a_start and a_end <= b_end


def _duplicate_in_group(entries, base_key: tuple, hit: SearchHit) -> bool:
    """True if a kept entry in this hit's group duplicates it.

    ``entries`` is an iterable of ``(key, existing_hit)`` pairs. A document
    hit's group is the single base key. A chunk hit's group is the base key
    plus every span-disambiguated variant (a nested
    ``(base_key, offset, length)``): containment must be checked against all
    kept spans, because a non-primary span may contain the new hit even
    though the base key holds a different span.
    """
    for key, existing in entries:
        if existing is None or existing.document_id != hit.document_id:
            continue
        if isinstance(hit, ChunkHit):
            if not isinstance(existing, ChunkHit):
                continue
            # A chunk hit's group is the base key plus its nested span
            # variants (``(base_key, offset, length)``); note the variant key
            # is the same arity as base_key, so match on the first element.
            same_group = (key == base_key
                          or (isinstance(key, tuple) and key[0] == base_key))
            if not same_group:
                continue
            if _spans_overlap_contained(existing, hit):
                return True
        elif key == base_key:
            return True
    return False


def _add_candidates(session, hits, warnings):
    """Admit hits into the master hits heap, honoring the standing rules.

    Returned and failed documents are suppressed; span-containment dedup
    applies within each (document, metadata) group. The heap is ordered by
    vector distance (hit.score); the encounter order is kept as a stable
    tie-breaker.
    """
    for hit in hits:
        if hit.document_id in session.returned or hit.document_id in session.failed_documents:
            continue
        try:
            key = _hit_key(hit)
        except (ValueError, TypeError):
            warnings.append("Discarded a hit with invalid retrieval metadata")
            continue
        if _duplicate_in_group(
            ((k, c.hit) for k, c in session.candidates.items()), key, hit,
        ):
            continue
        if isinstance(hit, ChunkHit):
            key = (key, hit.embedding_offset, hit.embedding_length)
        session.candidates[key] = Candidate(copy.deepcopy(hit), key, session.encounter)
        session.encounter += 1


def _returnable(session) -> list[Candidate]:
    return [c for c in session.candidates.values()
            if c.hit.document_id not in session.returned
            and c.hit.document_id not in session.failed_documents
            and not c.preparation_failed]


def _validate_native(batch, session):
    if not isinstance(batch, NativeSearchBatch):
        raise ValueError("Native discovery must return NativeSearchBatch or None")
    old = (session.native_document_offset, session.native_chunk_offset)
    new = (batch.document_offset, batch.chunk_offset)
    for before, after in zip(old, new):
        if type(after) is not int or after < before:
            raise ValueError("Invalid native continuation offset")
    if new == old:
        raise ValueError("Native discovery did not advance")
    if sum(isinstance(hit, DocumentHit) for hit in batch.hits) > session.native_round_budget:
        raise ValueError("Invalid native hit batch")


async def _native_round(indexer, collection, session, work) -> tuple[set[str], bool]:
    """Admission gate: fetch native candidates and index the new documents.

    Returns the newly indexed document IDs and whether the round failed
    (the source raised or returned an invalid batch). A failed round does not
    advance the native position, so a continuation retries it.

    Native hits are hints, not results. Each document hint must survive the
    Xapian gate (the source's own relevance filter, applied by
    native_search), then be indexed, then survive the cosine gate to enter
    the hits heap (via the re-query). Already-indexed hints do nothing
    further: the mainstream vector path surfaces them.
    """
    if session.native_done or session.native_round_budget == 0:
        return set(), False
    try:
        batch = await collection.native_search(
            session.query, document_limit=session.native_round_budget,
            chunk_limit=0,
            document_offset=session.native_document_offset,
            chunk_offset=session.native_chunk_offset,
        )
    except Exception:
        work.warn("Native discovery failed; continuation can retry")
        return set(), True
    if batch is None:
        session.native_done = True
        return set(), False
    try:
        _validate_native(batch, session)
    except Exception:
        work.warn("Native discovery failed; continuation can retry")
        return set(), True
    session.native_document_offset = batch.document_offset
    session.native_chunk_offset = batch.chunk_offset
    new_docs: set[str] = set()
    for hit in batch.hits:
        if isinstance(hit, ChunkHit):
            raise NotImplementedError("native chunk candidates")
        document_id = hit.document_id
        logger.debug("native hit for %s: %s native_score=%.4f",
                     collection.id, document_id, hit.score)
        try:
            created = await indexer.ensure_document_indexed(collection, document_id)
        except Exception:
            logger.exception("Failed to index native hit %s", document_id)
            continue
        if created:
            new_docs |= created
            session.session_indexed |= created
    return new_docs, False


async def _doc_summary_convergence(indexer, collection, session, new_docs, work):
    """Land document summaries (and embeddings) for newly indexed documents.

    Needed so the re-query can distance the documents' own rows. A document
    whose summary cannot be produced is left to the mainstream (its doc row
    is excluded by the summary gate) and its chunks are still re-queried.
    """
    for document_id in sorted(new_docs):
        try:
            await _document_summary(indexer, collection, document_id)
        except Exception:
            logger.warning("Could not summarize %s for the re-query", document_id)


async def _requery_hits(collection, vector, new_docs, threshold):
    """Fetch the doc and chunk rows for newly indexed documents, threshold-gated.

    Every matching row is returned (no offset/limit); the cosine gate and the
    newly-indexed scope bound the result. This is the only path by which a
    hinted document's rows enter the session (the mainstream excludes
    session-indexed documents).
    """
    documents = await _distance_hits(
        collection, vector, Document, 0, 0, threshold, scope_docs=new_docs,
    )
    chunks = await _distance_hits(
        collection, vector, DocumentChunk, 0, 0, threshold, scope_docs=new_docs,
    )
    return documents, chunks


async def _requery_round(collection, session, new_docs, work):
    """Re-query the newly indexed documents and admit their rows to the heap."""
    try:
        documents, chunks = await _requery_hits(
            collection, session.embedding, new_docs, session.min_cosine_distance,
        )
    except Exception as exc:
        work.warn(f"Re-query failed: {exc}")
        return
    _add_candidates(session, documents, work.warnings)
    _add_candidates(session, chunks, work.warnings)


async def _vector_round(collection, session, work) -> tuple[bool, bool]:
    """Mainstream vector discovery: one batch per unfinished stream, each
    bounded by its limit and excluding session-indexed documents.

    Returns whether the round made progress (advanced an offset or added
    candidates) and whether any active stream failed.
    """
    if session.vector_documents_done and session.vector_chunks_done:
        return False, False
    dl = 0 if session.vector_documents_done else session.document_limit
    cl = 0 if session.vector_chunks_done else session.chunk_limit
    if not dl and not cl:
        return False, False
    if session.embedding is None:
        session.embedding = await collection.context.embedding.query(session.natural_query)
    try:
        batch = await vector_search_batch(
            collection, session.embedding, dl, cl, session.min_cosine_distance,
            document_offset=session.vector_document_offset,
            chunk_offset=session.vector_chunk_offset,
            exclude=session.session_indexed or None,
        )
    except Exception as exc:
        work.warn("Vector discovery failed; continuation can retry")
        return False, True
    progress = False
    failed = False
    for active, kind, outcome in zip((dl, cl), ("document", "chunk"),
                                    (batch.documents, batch.chunks)):
        if not active:
            continue
        if isinstance(outcome, Exception):
            work.warn(f"Vector {kind} discovery failed; continuation can retry")
            failed = True
            continue
        name = f"vector_{kind}_offset"
        setattr(session, name, getattr(session, name) + len(outcome))
        if not outcome:
            setattr(session, f"vector_{kind}s_done", True)
        _add_candidates(session, outcome, work.warnings)
        progress = True
    return progress, failed


async def _rerank(indexer, collection, session, work):
    """Rerank everything still returnable and not yet reranked, in batches.

    A candidate that fails the rerank threshold is removed from the hits
    heap: it is never returned, neither as a rerank hit nor a vector hit.
    """
    if session.rerank_mode == "no" or session.reranker is None:
        return
    unreranked = [c for c in _returnable(session) if c.rerank_score is None]
    to_prepare = [c for c in unreranked if c.text is None]
    if to_prepare:
        outcomes = await asyncio.gather(*(
            _prepare_hit(indexer, collection, c.hit) for c in to_prepare
        ), return_exceptions=True)
        for c, outcome in zip(to_prepare, outcomes):
            c.preparation_attempts += 1
            if isinstance(outcome, asyncio.CancelledError):
                raise outcome
            if isinstance(outcome, BaseException):
                c.preparation_failed = True
                work.warn(f"Could not prepare hit for {c.hit.document_id}")
                logger.warning("Hit preparation failed: %s", outcome)
                if c.preparation_attempts >= 2:
                    del session.candidates[c.key]
            else:
                c.preparation_failed = False
                c.hit, c.text = outcome
    prepared = [c for c in unreranked if c.text is not None]
    if not prepared:
        return
    scores = await _score_texts(session.reranker, session.natural_query,
                                [c.text for c in prepared])
    for index, c in enumerate(prepared):
        c.text = None
        c.rerank_score = scores[index]
        logger.debug("reranked %s: rerank_score=%.4f", c.hit.document_id, scores[index])
        if scores[index] < session.min_rerank_score:
            del session.candidates[c.key]


async def _discover(indexer, collection, session, work) -> tuple[bool, bool]:
    """One discovery: native admission -> doc-summary convergence -> re-query
    -> vector. Grows the hits heap. The rerank is separate and re-done each
    advance for the unreranked candidates, so a failed (e.g. reranker) advance
    reuses its discovery on retry.

    Returns whether the round made progress and whether any stream failed.
    """
    failed = False
    progress = False
    new_docs, native_failed = await _native_round(indexer, collection, session, work)
    failed = failed or native_failed
    progress = progress or bool(new_docs)
    if new_docs:
        await _doc_summary_convergence(indexer, collection, session, new_docs, work)
        await _requery_round(collection, session, new_docs, work)
    vector_progress, vector_failed = await _vector_round(collection, session, work)
    failed = failed or vector_failed
    progress = progress or vector_progress
    return progress, failed


def _overlay_documents(session) -> list[str]:
    """Document IDs from the rerank overlay, by best rerank score."""
    grouped: dict[str, list[Candidate]] = {}
    for c in _returnable(session):
        if c.rerank_score is None or c.rerank_score < session.min_rerank_score:
            continue
        grouped.setdefault(c.hit.document_id, []).append(c)

    def order(item):
        document_id, cs = item
        return (-max(c.rerank_score for c in cs),
                min(c.encounter for c in cs), document_id)
    return [document_id for document_id, _ in sorted(grouped.items(), key=order)]


def _vector_documents(session) -> list[str]:
    """Document IDs from the hits heap, by best vector distance.

    A document competes by its best hit distance (the smaller of the document
    distance and the best chunk distance): with score = -distance, the best
    hit is the maximum score.
    """
    grouped: dict[str, list[Candidate]] = {}
    for c in _returnable(session):
        grouped.setdefault(c.hit.document_id, []).append(c)

    def order(item):
        document_id, cs = item
        return (-max(c.hit.score for c in cs),
                min(c.encounter for c in cs), document_id)
    return [document_id for document_id, _ in sorted(grouped.items(), key=order)]


def _draw_documents(session, work) -> list[str]:
    """Best-available page source, in display order.

    The rerank page (the overlay) when the mode allows it and it is full;
    otherwise the hits heap by vector distance with the loose-signal warning.
    A short overlay returns what is on hand rather than blocking (the pause
    is a refinement).
    """
    if session.reranker is None or session.rerank_mode == "no":
        return _vector_documents(session)
    overlay = _overlay_documents(session)
    if session.rerank_mode == "yes" or len(overlay) >= session.limit:
        return overlay
    work.warn(LOOSE_SIGNAL_WARNING)
    return _vector_documents(session)


def _page_candidates(session, document_ids) -> list[SearchHit]:
    ids = set(document_ids)
    return [c.hit for c in session.candidates.values() if c.hit.document_id in ids]


def _session_complete(session) -> bool:
    if not (session.vector_documents_done and session.vector_chunks_done
            and session.native_done):
        return False
    return all(c.hit.document_id in session.returned
               or c.hit.document_id in session.failed_documents
               or c.preparation_failed
               for c in session.candidates.values())


def _copy_page(page: SearchResult) -> SearchResult:
    """Copy loaded response data without copying SQLAlchemy instrumentation.

    deepcopy of instrumented relationship lists is unsafe. Rebuild transient
    ORM values from loaded columns and the eagerly loaded response relationships;
    no database reads occur, including on replay.
    """
    def clone_columns(record):
        return type(record)(**{
            column.key: copy.deepcopy(record.__dict__[column.key])
            for column in record.__table__.columns if column.key in record.__dict__
        })

    results = []
    for document, selected in page.results:
        if not isinstance(document, Document):
            results.append(copy.deepcopy((document, selected)))
            continue
        cloned_document = clone_columns(document)
        chunks = {}
        summaries = {}
        for chunk in document.chunks:
            cloned_chunk = clone_columns(chunk)
            summary = chunk.summary
            if summary is not None:
                if id(summary) not in summaries:
                    summaries[id(summary)] = clone_columns(summary)
                cloned_chunk.summary = summaries[id(summary)]
            else:
                cloned_chunk.summary = None
            chunks[chunk.chunk_id] = cloned_chunk
        cloned_document.chunks = list(chunks.values())
        cloned_document.summaries = list(summaries.values())
        results.append((cloned_document, [chunks[chunk.chunk_id] for chunk in selected]))
    return SearchResult(results, page.resume_cursor, page.warnings)


async def _advance(indexer, collection, session, store, *, initial):
    work = session.work
    if not work.discovery_done:
        progress, failed = await _discover(indexer, collection, session, work)
        if failed and not progress:
            # Every active stream failed and nothing advanced: signal a
            # retryable advance failure without rotating the cursor. The work
            # is left un-done so a continuation retries the discovery.
            raise SearchAdvanceError("Discovery failed without progress")
        work.discovery_done = True
    await _rerank(indexer, collection, session, work)
    document_ids = _draw_documents(session, work)
    selected_ids = document_ids[:session.limit]
    hits = _page_candidates(session, set(selected_ids))
    todo = [hit for hit in hits if hit.document_id not in work.assembly_attempted]
    if todo:
        # Assembly's per-document failures are omitted; successful results are
        # retained in PageWork before snapshot/commit so a retry need not reassemble.
        results = await assemble_hits(indexer, collection, todo)
        for document, chunks in results:
            work.assembled[document.document_id] = (document, chunks)
        for hit in todo:
            work.assembly_attempted.add(hit.document_id)
        for document_id in {hit.document_id for hit in todo} - work.assembled.keys():
            count = session.assembly_attempts.get(document_id, 0) + 1
            session.assembly_attempts[document_id] = count
            work.warn(f"Could not assemble document {document_id}")
            if count >= 2:
                session.failed_documents.add(document_id)
    page_results = [work.assembled[document_id] for document_id in selected_ids
                    if document_id in work.assembled]
    successful = {document.document_id for document, _ in page_results}
    # Snapshot before updating returned IDs or token window.
    snapshot = _copy_page(SearchResult(page_results, None, tuple(work.warnings)))
    session.returned.update(successful)
    complete = _session_complete(session)
    store.commit(session, snapshot, complete=complete, initial=initial)
    page = replace(snapshot, resume_cursor=session.current_cursor)
    session.cached_page = page
    if initial and complete:
        # A terminal initial response has no public replay token.
        store.remove(session)
    return page


async def search(
    indexer: Indexer, collection_id: str, query: str | None = None, limit: int = 5, *,
    document_candidate_limit: int | None = None,
    chunk_candidate_limit: int | None = None,
    native_round_budget: int | None = None,
    background_budget: int | None = None,
    rerank_query: str | None = None,
    cursor: str | None = None,
) -> SearchResult:
    """Advance discovery once or replay the latest page within a 60-minute session.

    ``query`` is required for a new search and may be omitted with ``cursor``.
    A nonblank ``rerank_query`` drives vector discovery and scoring while the
    original query drives native discovery. Resumes use saved queries; supplied
    mismatches add warnings without including the saved private query text.

    ``limit`` is a positive maximum number of distinct documents on the page.
    The mainstream candidate limits (``document_candidate_limit`` and
    ``chunk_candidate_limit``) are the per-stream round budget, defaulting to
    twice the limit; ``native_round_budget`` is the native candidates per round
    (default 3x the limit); ``background_budget`` bounds background work
    between requests (default 6x the limit). Candidate sizes, thresholds, and
    reranker are fixed for the session; conflicting explicit values on resume
    raise ValueError.

    A short or empty page may have a continuation. Each advancement runs one
    round (native admission, re-query of newly indexed documents, mainstream
    vector discovery, and rerank) and draws a page from the hits heap. Rerank
    thresholds and the rerank mode are fixed for the session.

    The latest consumed cursor replays the cached page regardless of a changed
    page limit. Advancing its successor invalidates the older replay token.
    InvalidSearchCursor covers unknown, expired, old, and wrong-source tokens;
    SearchAdvanceError indicates a retryable operation failure.
    """
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer")
    collection = indexer.context.collections[collection_id]
    store = collection._search_sessions
    initial = cursor is None
    override = rerank_query if rerank_query and rerank_query.strip() else None
    if initial:
        if query is None:
            raise ValueError("query is required without a cursor")
        dl = document_candidate_limit if document_candidate_limit is not None else limit * 2
        cl = chunk_candidate_limit if chunk_candidate_limit is not None else limit * 2
        nr = native_round_budget if native_round_budget is not None else limit * 3
        bb = background_budget if background_budget is not None else limit * 6
        if type(dl) is not int or type(cl) is not int or dl < 0 or cl < 0 or not (dl or cl):
            raise ValueError("Candidate limits must be nonnegative with at least one enabled type")
        if type(nr) is not int or nr < 0:
            raise ValueError("native_round_budget must be a nonnegative integer")
        if type(bb) is not int or bb < 0:
            raise ValueError("background_budget must be a nonnegative integer")
        reranker = collection.reranker
        if reranker is None:
            rerank_mode = "no"
        else:
            rerank_mode = getattr(collection.config, "rerank_mode", "no")
            if rerank_mode == "no":
                # A reranker is configured (via the legacy ``rerank`` bool)
                # without an explicit mode: use the plan's default.
                rerank_mode = "background"
        if reranker is not None:
            try:
                await reranker.setup()
            except Exception as exc:
                raise SearchAdvanceError("Could not initialize reranker") from exc
        session = SearchSession(
            query, override, override or query, limit, dl, cl, nr, bb,
            collection.config.min_cosine_distance, collection.config.min_rerank_score,
            reranker, rerank_mode,
            vector_documents_done=dl == 0, vector_chunks_done=cl == 0,
        )
        store.add(session)
        token = session.current_cursor
    else:
        token = cursor
        session = store.lookup(token)
    warnings = []
    if query is not None and query != session.query:
        warnings.append("query differs from this search; using the saved query")
    if rerank_query is not None and override != session.rerank_query:
        warnings.append("rerank_query differs from this search; using the saved rerank query")
    async with session.lock:
        # Recheck after waiting; another advancement may have expired this token.
        store.lookup(token)
        for supplied, saved in ((document_candidate_limit, session.document_limit),
                                (chunk_candidate_limit, session.chunk_limit),
                                (native_round_budget, session.native_round_budget),
                                (background_budget, session.background_budget)):
            if supplied is not None and supplied != saved:
                raise ValueError("Candidate limits cannot change while resuming")
        store.touch(session)
        if token == session.previous_cursor:
            return replace(_copy_page(session.cached_page),
                           warnings=session.cached_page.warnings + tuple(warnings))
        if token != session.current_cursor:
            raise InvalidSearchCursor()
        if session.task is None or session.task.done():
            if session.work is None:
                session.work = PageWork()
            session.task = asyncio.create_task(
                _advance(indexer, collection, session, store, initial=initial),
            )
            # Retrieve unobserved exceptions when every waiter disconnects.
            session.task.add_done_callback(lambda task: store.task_finished(session, task))
        task = session.task
    try:
        page = await asyncio.shield(task)
    except BaseException:
        if initial and task.done():
            store.remove(session)
        raise
    return replace(_copy_page(page), warnings=page.warnings + tuple(warnings))
