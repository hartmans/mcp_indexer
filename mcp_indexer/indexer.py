import argparse
import asyncio
import heapq
import itertools
import json
import logging
import re
import traceback
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, List, Optional

from sqlalchemy import delete, func, or_, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from mcp_indexer.config import FULL_DOCUMENT_LENGTH, DEFAULT_SUMMARY_LENGTH
from mcp_indexer.context import Context
from mcp_indexer.llm import VECTOR_DIMENSIONS
from mcp_indexer.models import ChunkSummary, Document, DocumentChunk, FailedDocument, IndexingWork, deserialize_metadata
from mcp_indexer.plugins.base import DocumentHandle, DocumentSource, DocumentNotFoundError, create_embedding_chunks
from mcp_indexer.retrieval import fetch_chunk

logger = logging.getLogger(__name__)

def normalize_keywords(keywords: str | list[str]) -> list[str]:
    """
    Maps a string or list of keywords to a sorted list of normalized keywords.
    Ignores whitespace in strings, splits on commas, lowercases,
    replaces '_' with '-', and validates against /[-a-z0-9.]+/ .
    """
    if isinstance(keywords, str):
        # Ignore whitespace and split on comma
        raw_list = keywords.replace(" ", "").split(",") if keywords else []
    elif isinstance(keywords, list):
        raw_list = keywords
    else:
        return []

    normalized = set()
    for k in raw_list:
        k = k.strip().lower().replace("_", "-")
        if not k:
            continue
        # Confirm it matches /[-a-z0-9.]+/
        if re.fullmatch(r"[-a-z0-9.]+", k):
            normalized.add(k)

    return sorted(list(normalized))


INDEXING_WORKERS = 64
MONITOR_INTERVAL_SECONDS = 30.0
MONITOR_STALL_THRESHOLD_SECONDS = 40.0
DEBUG_STATS_FILENAME = "indexer-stats.jsonl"

def monitor_time() -> float:
    import time

    return time.monotonic()


@dataclass
class SemanticChunkPlan:
    # Sized embedding chunks for this semantic chunk, in order. The
    # join equals the semantic chunk's text; each chunk's char offset
    # within it is cumulative over the list.
    embedding_chunks: list[str]


@dataclass
class ReconstructedSemanticChunk:
    rows: list[DocumentChunk]
    text: str


# Dispatch priorities for queued work; smaller is more urgent, and free
# worker slots fill in this order. Work initiated by the request entries
# (ensure_document_indexed, summarize_results) runs at the request's
# priority so it fills free slots ahead of pass work.
PRIORITY_ENSURE = 0
PRIORITY_SUMMARIZE_RESULTS = 1
PRIORITY_TRIGGERED_DOC_SUMMARY = 2
PRIORITY_CHUNK_SUMMARY = 3
PRIORITY_DOC_SUMMARY = 4
PRIORITY_INDEX = 5


def _mark_exception_retrieved(fut: asyncio.Future) -> None:
    """Keep a fire-and-forget failure from warning on collection."""
    if not fut.cancelled():
        with suppress(Exception):
            fut.exception()


@dataclass
class _WorkItem:
    """One unit of queued work.

    ``dedup_key`` is the (factory, key) pair under which the run is
    deduplicated; concurrent submissions for it share one run and one
    future. ``dispatched`` marks runs the dispatcher has started.
    """
    factory: Callable[..., Any]
    priority: int
    order: int
    source: DocumentSource
    document_id: str
    kwargs: dict
    future: asyncio.Future
    dedup_key: tuple | None = None
    dispatched: bool = False


class Indexer:
    """
    Orchestrates indexing, chunk summarization, and document summarization.
    """

    def __init__(self, context: Context, debug: bool = False):
        self.context = context
        self.server_config = context.config.get_server_config()
        self.debug = debug
        self._work_capacity = INDEXING_WORKERS
        self._order = itertools.count()
        # Queued work: the heap orders it by (priority, order); the
        # pending map keeps items alive until dispatch, and a pop must
        # only ever find live, up-to-date entries.
        self._heap: list[tuple[int, int]] = []
        self._pending: dict[int, _WorkItem] = {}
        # Dispatched, unfinished work; the single source of truth for what
        # is running, for the idle signal, and for the capacity gate.
        self._in_flight: dict[asyncio.Task, _WorkItem] = {}
        # Deduplicated runs, keyed by (factory, key); at most one queued or
        # in-flight run per key, regardless of which caller submitted it.
        self._live: dict[tuple, _WorkItem] = {}
        # _wake wakes the dispatcher (submission, or capacity freed);
        # _idle signals wait_for_idle (nothing queued or running).
        self._wake = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._dispatcher: Optional[asyncio.Task] = None
        self._monitor_task: Optional[asyncio.Task] = None
        self._debug_stats_path = Path(DEBUG_STATS_FILENAME)
        # Pass-level document summarization; the trigger consults it. The MCP
        # path runs no passes and treats summarization as enabled.
        self._document_summaries_enabled = True

    def _require_built_collections(self) -> None:
        if not self.context.collections:
            raise ValueError(
                "Context has no collections; call Context.build_collections() before creating an Indexer."
            )

    async def _get_failed_documents(self, source: DocumentSource) -> set[str]:
        """Get set of document_ids that failed to process for this collection."""
        async with self.context.get_session() as session:
            result = await session.execute(
                select(FailedDocument.document_id).where(
                    FailedDocument.collection_id == source.id
                )
            )
            return set(result.scalars().all())

    async def _record_failure(self, source: DocumentSource, document_id: str, reason: str) -> None:
        """Record a failure for a document.

        Also retires any pending work entry targeting the failed document:
        handled failures are recorded, not retried, and must not block the
        parent's summarization readiness or reappear on every restart.
        """
        async with self.context.get_session() as session:
            failed = FailedDocument(
                collection_id=source.id,
                document_id=document_id,
                failure_reason=reason,
            )
            await session.merge(failed)
            await session.execute(delete(IndexingWork).where(
                IndexingWork.collection_id == source.id,
                IndexingWork.document_id == document_id,
            ))
            await session.commit()
        # A failed target no longer blocks its parent's readiness (failed
        # children are excluded), so the parent may be ready right now.
        self._trigger_document_summary(source, document_id, for_parent=True)

    async def index_all(
        self,
        *,
        index: bool = True,
        summarize_chunks: bool = True,
        summarize_documents: bool = True,
        maintenance: bool = False,
    ):
        await self.context.build_collections()
        # Pass-level document summarization; completion triggers consult it,
        # so a pass with summarize_documents off stays silent about document
        # summaries even while its indexing and chunk work completes.
        self._document_summaries_enabled = summarize_documents
        loops = []
        for source in self.context.collections.values():
            if maintenance:
                loops.append(self.maintain_collection(source))
            if index:
                loops.append(self.index_collection(source))
            if summarize_chunks:
                loops.append(self.summarize_chunks_collection(source))
            if summarize_documents:
                loops.append(self.summarize_documents_collection(source))

        if loops:
            await asyncio.gather(*loops)
        await self.wait_for_idle()

    async def index_collection(self, source: DocumentSource):
        if source.indexing_mode != "full":
            return
        # Durable work published by earlier parent commits (and not yet
        # retired) is processed first, then source discovery proceeds.
        await self._index_pending_work(source)
        pointers = []
        async for pointer in source.get_documents(last_modified=None):
            pointers.append(pointer)
            if len(pointers) == 256:
                await self._index_discovered_documents(source, pointers)
                pointers = []
        if pointers:
            await self._index_discovered_documents(source, pointers)

    async def _index_pending_work(self, source: DocumentSource) -> None:
        """Process pending indexing_work rows until none remain.

        Work rows are created atomically with a parent's commit; the parent
        then schedules its children directly. Rows therefore survive only
        across process stops, so this pass is the recovery path. Each batch
        is awaited before the next scan: every row seen at the start of an
        iteration is retired by the end of its gather (the index commit or
        the failure record retires it), and newly published rows come only
        from the batch just awaited, so the pass is bounded by the trees it
        recovers.
        """
        while True:
            async with self.context.get_session() as session:
                rows = (await session.execute(
                    select(IndexingWork.document_id)
                    .where(IndexingWork.collection_id == source.id)
                    .order_by(IndexingWork.document_id)
                    .limit(256),
                )).scalars().all()
            if not rows:
                return
            failed_docs = await self._get_failed_documents(source)
            futures = []
            for document_id in rows:
                future = await self._index_work_row(
                    source, document_id, failed_docs, PRIORITY_INDEX,
                )
                if future is not None:
                    futures.append(future)
            if futures:
                await asyncio.gather(*futures, return_exceptions=True)

    async def _retire_work(self, source: DocumentSource, document_id: str) -> None:
        """Delete the pending work entry targeting document_id, if any."""
        async with self.context.get_session() as session:
            await session.execute(delete(IndexingWork).where(
                IndexingWork.collection_id == source.id,
                IndexingWork.document_id == document_id,
            ))
            await session.commit()

    async def _index_discovered_documents(self, source: DocumentSource, pointers) -> None:
        document_ids = [pointer.document_id for pointer in pointers]
        async with self.context.get_session() as session:
            existing_docs = set((await session.execute(select(Document.document_id).where(
                Document.collection_id == source.id,
                Document.document_id.in_(document_ids),
            ))).scalars().all())
            failed_docs = set((await session.execute(select(FailedDocument.document_id).where(
                FailedDocument.collection_id == source.id,
                FailedDocument.document_id.in_(document_ids),
            ))).scalars().all())
        for pointer in pointers:
            if pointer.document_id in existing_docs:
                continue
            if pointer.document_id in failed_docs:
                logger.info(
                    "Skipping failed document %s in collection %s",
                    pointer.document_id,
                    source.id,
                )
                continue

            self.submit(
                PRIORITY_INDEX,
                self.index_document,
                source=source, document_id=pointer.document_id,
                key=(source.id, pointer.document_id),
                pointer=pointer,
            )

    async def maintain_collection(self, source: DocumentSource) -> None:
        """Refresh/remove stored local IDs, without enumerating the source corpus."""
        after = None
        while True:
            statement = select(Document.document_id, Document.last_modified).where(
                Document.collection_id == source.id,
            ).order_by(Document.document_id).limit(256)
            if after is not None:
                statement = statement.where(Document.document_id > after)
            async with self.context.get_session() as session:
                rows = (await session.execute(statement)).all()
            if not rows:
                return
            for document_id, last_modified in rows:
                try:
                    pointer = await source.fetch_document(document_id)
                except DocumentNotFoundError:
                    async with self.context.get_session() as session:
                        await session.execute(delete(Document).where(
                            Document.collection_id == source.id,
                            Document.document_id == document_id,
                        ))
                        await session.execute(delete(FailedDocument).where(
                            FailedDocument.collection_id == source.id,
                            FailedDocument.document_id == document_id,
                        ))
                        await session.commit()
                    logger.info("Removed %s:%s", source.id, document_id)
                    continue
                except Exception:
                    logger.exception("Could not maintain %s:%s", source.id, document_id)
                    continue
                if pointer.last_modified != last_modified:
                    self.submit(
                        PRIORITY_INDEX,
                        self.index_document,
                        source=source, document_id=document_id,
                        key=(source.id, document_id),
                        pointer=pointer,
                    )
            after = rows[-1][0]

    async def ensure_document_indexed(
        self, source: DocumentSource, document_id: str, *, retry_failed: bool = False,
    ) -> set[str]:
        """Persist a local document ID if absent; never probe an existing document.

        A child row implies its parent row exists, so when the requested ID
        has no ancestors in the database the missing ancestors are indexed
        first, from the root down to the requested child. Sibling subtrees
        are not completed; they remain ordinary discovered child work.

        The request runs immediately in its caller; the index runs it
        initiates are queued at the ensure priority, so they fill free
        worker slots ahead of pass work.

        Returns the set of newly created document IDs (the requested ID plus
        any missing ancestors). Empty when the document already existed.
        """
        async with self.context.get_session() as session:
            if await session.get(Document, (source.id, document_id)) is not None:
                return set()
        return await self._ensure_indexed_walk(source, document_id, retry_failed=retry_failed)

    async def _ensure_indexed_walk(
        self, source: DocumentSource, document_id: str, *, retry_failed: bool,
    ) -> set[str]:
        """Index missing ancestors, from the root down to the requested ID."""
        # Walk up the ID hierarchy, collecting missing ancestors.
        missing_ancestors: list[str] = []
        node = document_id
        while True:
            parent, _, _ = node.rpartition(":")
            if not parent:
                break
            async with self.context.get_session() as session:
                if await session.get(Document, (source.id, parent)) is not None:
                    break
            missing_ancestors.append(parent)
            node = parent
        created: set[str] = set()
        for ancestor in reversed(missing_ancestors):
            await self._ensure_document_row(source, ancestor, retry_failed=retry_failed)
            created.add(ancestor)
        await self._ensure_document_row(source, document_id, retry_failed=retry_failed)
        created.add(document_id)
        return created

    async def _ensure_document_row(
        self, source: DocumentSource, document_id: str, *, retry_failed: bool = False,
    ) -> None:
        """Index a single document ID (callers establish ancestor rows).

        The index run is queued at the ensure priority; its failure record
        is owned by its completion, so a failure simply raises to the caller.
        """
        async with self.context.get_session() as session:
            failure = await session.get(FailedDocument, (source.id, document_id))
        if failure is not None and not retry_failed:
            raise RuntimeError(f"Previously failed document {document_id}: {failure.failure_reason}")
        await self.submit(
            PRIORITY_ENSURE,
            self.index_document,
            source=source, document_id=document_id,
            key=(source.id, document_id),
        )

    async def summarize_chunks_collection(self, source: DocumentSource):
        """Schedule chunk summaries for every doc that warrants them.

        A doc is scheduled when it still has an unsummarized chunk and the
        should_summarize_chunks predicate holds: at or above
        FULL_DOCUMENT_LENGTH with multiple semantic chunks, or above the
        summary cap. Docs below FULL_DOCUMENT_LENGTH are served as full
        inline text by fetch, so their chunk summaries are never used; a
        single semantic chunk at or below the summary cap is the whole
        document, so a per-chunk summary adds nothing.
        """
        failed_docs = await self._get_failed_documents(source)
        summary_length = self.summary_length(source)
        async with self.context.get_session() as session:
            # Per-doc stats over semantic chunks (each chunk's root row).
            total = func.coalesce(func.sum(DocumentChunk.semantic_length), 0)
            n = func.count(func.distinct(DocumentChunk.semantic_chunk_id))
            stats = (
                select(
                    DocumentChunk.document_id.label("document_id"),
                    total.label("total"),
                    n.label("n"),
                )
                .where(
                    DocumentChunk.collection_id == source.id,
                    DocumentChunk.order == DocumentChunk.semantic_chunk_id,
                )
                .group_by(DocumentChunk.document_id)
                .subquery()
            )
            unsummarized = (
                select(DocumentChunk.document_id)
                .where(
                    DocumentChunk.collection_id == source.id,
                    DocumentChunk.summary_span.is_(None),
                )
                .distinct()
            )
            stmt = (
                select(stats.c.document_id)
                .where(
                    stats.c.total >= FULL_DOCUMENT_LENGTH,
                    or_(stats.c.n > 1, stats.c.total > summary_length),
                    stats.c.document_id.in_(unsummarized),
                )
                .order_by(stats.c.document_id)
            )
            if failed_docs:
                stmt = stmt.where(stats.c.document_id.not_in(failed_docs))
            result = await session.execute(stmt)
            document_ids = result.scalars().all()

        if not document_ids:
            return

        for document_id in document_ids:
            self.submit(
                PRIORITY_CHUNK_SUMMARY,
                self.summarize_document_chunks,
                source=source, document_id=document_id,
                key=(source.id, document_id),
            )

        await self.wait_for_idle()

    async def summarize_results(
        self, collection_id: str, document_ids: Iterable[str]
    ) -> None:
        """Bring the requested documents' summary trees to summarized state.

        Each requested document is indexed first (establishing its row and
        its ancestors), and its tree is then summarized bottom-up to the
        ultimate parent -- the full subtree, since a parent's summary is
        built from its children's.

        The request runs immediately in its caller and awaits only the work
        it initiates (and runs already queued or in flight for the same
        document); that work is queued at the summarize_results priority,
        so it fills free worker slots ahead of pass work. The request never
        waits on the process idle mechanism. Failed documents follow the
        general failure rules.
        """
        document_ids = set(document_ids)
        if not document_ids:
            return

        source = self.context.collections[collection_id]
        await self._summarize_results_walk(source, sorted(document_ids))

    async def _summarize_results_walk(
        self, source: DocumentSource, document_ids: list[str],
    ) -> None:
        """Converge each requested document's tree, bottom-up, awaited."""
        failed_docs = await self._get_failed_documents(source)
        for document_id in document_ids:
            if document_id in failed_docs:
                continue
            await self.ensure_document_indexed(source, document_id)

        live_ids = [document_id for document_id in document_ids if document_id not in failed_docs]
        ultimates = sorted({
            await self._ultimate_parent(source, document_id)
            for document_id in live_ids
        })
        for ultimate in ultimates:
            await self._summarize_subtree(source, ultimate)

    async def _ultimate_parent(self, source: DocumentSource, document_id: str) -> str:
        """Walk the stored parent chain up to the root of the tree."""
        node = document_id
        while True:
            async with self.context.get_session() as session:
                doc = await session.get(Document, (source.id, node))
            parent = doc.parent_document_id if doc is not None else None
            if parent is None:
                return node
            node = parent

    async def _summarize_subtree(self, source: DocumentSource, document_id: str) -> None:
        """Converge the document's subtree to summarized state, bottom-up.

        Pending child work is indexed first, the children's subtrees are
        converged, then the document's own chunk summaries and document
        summary run. The handle is probed once per document: the probe's
        summary is passed to the document-summary run, and whether the
        summary needs span summaries sets the chunk-summary priority. A
        summary that is not ready when it runs simply yields no summary (the
        readiness gate is not overridden); completion triggers keep the tree
        converging in the background.
        """
        failed_docs = await self._get_failed_documents(source)
        if document_id in failed_docs:
            return
        await self._index_subtree_work(source, document_id)
        async with self.context.get_session() as session:
            doc = await session.get(
                Document, (source.id, document_id),
                options=[selectinload(Document.chunks)],
            )
            child_ids = (await session.execute(
                select(Document.document_id).where(
                    Document.collection_id == source.id,
                    Document.parent_document_id == document_id,
                )
            )).scalars().all()
        if doc is None:
            return
        total = sum(
            chunk.semantic_length or 0
            for chunk in doc.chunks
            if chunk.is_semantic_chunk
        )
        n_semantic_chunks = sum(
            1 for chunk in doc.chunks if chunk.is_semantic_chunk
        )
        needs_chunks, handle_summary = await self.doc_summary_needs_chunks(
            source, doc,
        )
        if child_ids:
            await asyncio.gather(*(
                self._summarize_subtree(source, child_id)
                for child_id in child_ids
            ))
        await self._summarize_result_chunks(
            source, document_id, needs_chunks, total, n_semantic_chunks,
        )
        async with self.context.get_session() as session:
            needs_summary = (await session.execute(
                select(Document.summary).where(
                    Document.collection_id == source.id,
                    Document.document_id == document_id,
                )
            )).scalar_one_or_none()
        if needs_summary == "":
            # A failed run is recorded by its completion and simply yields
            # no summary; the tree keeps converging through the triggers.
            future = self.submit(
                PRIORITY_SUMMARIZE_RESULTS,
                self.summarize_document,
                source=source, document_id=document_id,
                handle_summary=handle_summary,
                key=(source.id, document_id),
            )
            try:
                await future
            except Exception:
                pass

    async def _index_subtree_work(
        self, source: DocumentSource, document_id: str,
    ) -> None:
        """Index the document's pending direct-child work targets, awaited.

        The work rows were published atomically with the parent's last
        index commit; each target is resolved once here, and its row retires
        with the index commit (or the failure record). Index failures are
        absorbed: the failed target is excluded from the tree per the
        general failure rules.
        """
        async with self.context.get_session() as session:
            rows = (await session.execute(
                select(IndexingWork.document_id).where(
                    IndexingWork.collection_id == source.id,
                    IndexingWork.parent_document_id == document_id,
                )
            )).scalars().all()
        if not rows:
            return
        failed_docs = await self._get_failed_documents(source)
        futures = []
        for child_id in rows:
            future = await self._index_work_row(
                source, child_id, failed_docs, PRIORITY_SUMMARIZE_RESULTS,
            )
            if future is not None:
                futures.append(future)
        if futures:
            await asyncio.gather(*futures, return_exceptions=True)

    async def _index_work_row(
        self,
        source: DocumentSource,
        document_id: str,
        failed_docs: set[str],
        priority: int,
    ) -> asyncio.Future | None:
        """Resolve one pending work row targeting document_id.

        Retires the row when the target is failed, gone, or unchanged since
        it was last indexed; otherwise queues an index run at the caller's
        priority and returns its future. The row retires atomically with the
        index commit (or the failure record).
        """
        if document_id in failed_docs:
            # Failure exclusion: a failed target never stalls a parent or
            # reappears on every restart.
            await self._retire_work(source, document_id)
            return None
        try:
            pointer = await source.fetch_document(document_id)
        except DocumentNotFoundError:
            # The child is gone; the parent's next successful enumeration
            # (or maintenance) reconciles any row.
            await self._retire_work(source, document_id)
            return None
        async with self.context.get_session() as session:
            stored = await session.get(Document, (source.id, document_id))
        if stored is not None and stored.last_modified == pointer.last_modified:
            # Unchanged since it was indexed; the work is done.
            await self._retire_work(source, document_id)
            return None
        return self.submit(
            priority,
            self.index_document,
            source=source, document_id=document_id,
            key=(source.id, document_id),
            pointer=pointer,
        )

    async def _summarize_result_chunks(
        self, source: DocumentSource, document_id: str, needs_chunks: bool,
        total: int, n_semantic_chunks: int,
    ) -> None:
        """Chunk-level summaries for one document, awaited to completion.

        The priority reflects whether the document summary needs them: a doc
        whose summary depends on span summaries (needs_chunks) gets them at
        the summarize_results priority; other docs that still warrant chunk
        summaries get them at the lower chunk-summary priority. Docs that
        need no chunk summaries at all are skipped.
        """
        async with self.context.get_session() as session:
            result = await session.execute(
                select(DocumentChunk.document_id).where(
                    DocumentChunk.collection_id == source.id,
                    DocumentChunk.document_id == document_id,
                    DocumentChunk.summary_span.is_(None),
                ).distinct()
            )
            has_unsummarized = result.first() is not None
        if not has_unsummarized:
            return
        if needs_chunks:
            priority = PRIORITY_SUMMARIZE_RESULTS
        elif self.should_summarize_chunks(source, total, n_semantic_chunks):
            priority = PRIORITY_CHUNK_SUMMARY
        else:
            return
        await self.submit(
            priority,
            self.summarize_document_chunks,
            source=source, document_id=document_id,
            key=(source.id, document_id),
        )

    async def _summarization_ready(self, source: DocumentSource, document_id: str) -> bool:
        """Tree readiness for bottom-up document summarization.

        Ready when no work entry targets the document or any descendant
        (failed targets retire their work entries when the failure is
        recorded, so they neither block nor retry) and every non-failed
        child row has a summary. Never waits; a not-ready document is left
        for a completion trigger or a later pass.
        """
        if await self._has_pending_subtree_work(source, document_id):
            return False
        failed_docs = await self._get_failed_documents(source)
        async with self.context.get_session() as session:
            rows = (await session.execute(
                select(Document.document_id, Document.summary).where(
                    Document.collection_id == source.id,
                    Document.parent_document_id == document_id,
                )
            )).all()
        for child_id, child_summary in rows:
            if child_id in failed_docs:
                continue
            if child_summary == "":
                return False
        return True

    async def _has_pending_subtree_work(
        self, source: DocumentSource, document_id: str
    ) -> bool:
        """True while any work entry targets the document or a descendant.

        Descendant IDs extend the document's ID with hierarchy separators,
        so the exact ID plus a prefix match covers the subtree; LIKE
        metacharacters in the ID are escaped.
        """
        escaped = (
            document_id.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        async with self.context.get_session() as session:
            result = await session.execute(
                select(IndexingWork.document_id).where(
                    IndexingWork.collection_id == source.id,
                    or_(
                        IndexingWork.document_id == document_id,
                        IndexingWork.document_id.like(
                            f"{escaped}:%", escape="\\",
                        ),
                    ),
                ).limit(1)
            )
            return result.first() is not None

    async def summarize_documents_collection(self, source: DocumentSource):
        """Single catch-up pass: schedule a summary for every doc ready now.

        Not a pump: documents that become ready while this pass's tasks run
        are picked up by the completion triggers (which fire on the parent
        when a child's summary lands), and work that finished in an earlier
        process is caught here because triggers are process-local. The pass
        boundary's wait_for_idle converges the tasks the triggers schedule.
        Failed documents follow the general failure rules and are excluded.
        """
        failed_docs = await self._get_failed_documents(source)
        async with self.context.get_session() as session:
            result = await session.execute(
                select(Document.document_id).where(
                    Document.collection_id == source.id,
                    Document.summary == "",
                )
            )
            candidates = result.scalars().all()
        for document_id in candidates:
            if document_id in failed_docs:
                continue
            if not await self._summarization_ready(source, document_id):
                continue
            self.submit(
                PRIORITY_DOC_SUMMARY,
                self.summarize_document,
                source=source, document_id=document_id,
                key=(source.id, document_id),
            )

    def submit(
        self,
        priority: int,
        factory: Callable[..., Any],
        *,
        source: DocumentSource,
        document_id: str,
        key: tuple | None = None,
        **kwargs: Any,
    ) -> asyncio.Future:
        """Queue one unit of work and return a future for its result.

        A single dispatcher fills free worker slots with the most urgent
        queued work; done callbacks free capacity and wake it. At
        dispatch the queue starts the work with
        ``factory(source=source, document_id=document_id, **kwargs)`` and
        wraps whatever awaitable it returns, so the work's inputs are the
        submission's own arguments.

        ``key`` deduplicates per-document runs: the dedup key is the pair
        (factory, key), so a submission under an existing key joins the
        run already queued or in flight and returns a future on the same
        result. A joining submission for a still-queued run may inflate
        its priority; the latest submission's arguments win.

        The returned future is shielded per submission: asyncio cancels
        the future a task awaits when the task is cancelled, so each
        wait is isolated -- cancelling one waiter abandons only that
        wait, while the run and the remaining waiters are unaffected.
        """
        loop = asyncio.get_running_loop()
        dedup_key = (factory, key) if key is not None else None
        if dedup_key is not None:
            existing = self._live.get(dedup_key)
            if existing is not None:
                if not existing.dispatched:
                    existing.source = source
                    existing.document_id = document_id
                    existing.kwargs = kwargs
                    if priority < existing.priority:
                        self._inflate_priority(existing, priority)
                return self._shielded(existing.future)
        item = _WorkItem(
            factory=factory,
            priority=priority,
            order=next(self._order),
            source=source,
            document_id=document_id,
            kwargs=kwargs,
            future=loop.create_future(),
            dedup_key=dedup_key,
        )
        item.future.add_done_callback(_mark_exception_retrieved)
        if dedup_key is not None:
            self._live[dedup_key] = item
        self._pending[item.order] = item
        heapq.heappush(self._heap, (item.priority, item.order))
        self._idle.clear()
        self._wake.set()
        self._ensure_dispatcher()
        return self._shielded(item.future)

    @staticmethod
    def _shielded(future: asyncio.Future) -> asyncio.Future:
        """A shielded wait on a run's future, see submit.

        The callback keeps a fire-and-forget failure on the shield from
        warning: the run's own future is already covered.
        """
        shielded = asyncio.shield(future)
        shielded.add_done_callback(_mark_exception_retrieved)
        return shielded

    def _inflate_priority(self, item: _WorkItem, priority: int) -> None:
        """Raise a queued item's priority, invalidating its heap entry."""
        del self._pending[item.order]
        item.priority = priority
        item.order = next(self._order)
        self._pending[item.order] = item
        heapq.heappush(self._heap, (item.priority, item.order))

    def _ensure_dispatcher(self) -> None:
        if self._dispatcher is None or self._dispatcher.done():
            self._dispatcher = asyncio.create_task(self._dispatch_loop())

    async def _dispatch_loop(self) -> None:
        try:
            while True:
                self._dispatch_ready()
                if not self._in_flight and not self._pending:
                    return
                self._wake.clear()
                if self._dispatch_ready():
                    # A submission raced the clear; loop and dispatch it.
                    continue
                await self._wake.wait()
        finally:
            if self._dispatcher is asyncio.current_task():
                self._dispatcher = None

    def _dispatch_ready(self) -> bool:
        """Dispatch every queued item that can run now; report progress."""
        dispatched = False
        while self._heap:
            priority, order = self._heap[0]
            item = self._pending.get(order)
            if item is None or item.priority != priority or item.order != order:
                # Stale entry: the item was inflated after it was pushed.
                heapq.heappop(self._heap)
                continue
            if len(self._in_flight) >= self._work_capacity:
                break
            heapq.heappop(self._heap)
            del self._pending[item.order]
            self._dispatch_item(item)
            dispatched = True
        return dispatched

    def _dispatch_item(self, item: _WorkItem) -> None:
        # Submission never waits for a slot (a parent scheduling children
        # must not block on child capacity); the capacity gate is the
        # check above, and the work itself runs in its own task. The runner
        # keeps a synchronous factory failure from killing the dispatcher:
        # it lands as an ordinary task failure.
        item.dispatched = True
        task = asyncio.ensure_future(self._run_item(item))
        task.add_done_callback(lambda done, item=item: self._on_work_done(item, done))
        self._in_flight[task] = item
        self._ensure_monitor_task()

    async def _run_item(self, item: _WorkItem) -> Any:
        try:
            return await item.factory(
                source=item.source, document_id=item.document_id, **item.kwargs,
            )
        except Exception as exc:
            # Record the failure inside the run so its record is committed
            # before the task completes -- wait_for_idle therefore cannot
            # return before the record lands. A recording failure must not
            # mask the original error.
            tb_str = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )
            if len(tb_str) > 1000:
                tb_str = tb_str[:997] + "..."
            with suppress(Exception):
                await self._record_failure(
                    item.source, item.document_id,
                    f"{type(exc).__name__}: {exc}\n{tb_str}",
                )
            raise

    def _trigger_document_summary(
        self, source: DocumentSource, document_id: str, *, for_parent: bool,
    ) -> None:
        """Completion trigger.

        When content work succeeds on a document -- or a failure is recorded
        for one -- exactly one document's summary readiness just changed: the
        document itself for its own indexing/chunk work, its parent for a
        finished (or failed) child. If document summarization is enabled for
        this run, queue a summary on it; the shared dedup key collapses
        concurrent triggers for the same document into one run.
        """
        if not self._document_summaries_enabled:
            return
        if for_parent:
            parent = self._parent_of(document_id)
            if parent is None:
                return
            document_id = parent
        self.submit(
            PRIORITY_TRIGGERED_DOC_SUMMARY,
            self.summarize_document,
            source=source, document_id=document_id,
            key=(source.id, document_id),
        )

    def _ensure_monitor_task(self) -> None:
        if self._monitor_task is None or self._monitor_task.done():
            self._monitor_task = asyncio.create_task(
                self._monitor_running_documents()
            )

    async def _monitor_running_documents(self) -> None:
        last_run = monitor_time()
        previous_tasks: set[asyncio.Task] = set()
        try:
            while True:
                running_items = list(self._in_flight.items())
                if not running_items:
                    return
                await asyncio.sleep(MONITOR_INTERVAL_SECONDS)
                now = monitor_time()
                elapsed = now - last_run
                last_run = now

                if elapsed > MONITOR_STALL_THRESHOLD_SECONDS:
                    logger.error(
                        "Indexing monitor woke after %.2fs, exceeding the %.2fs threshold",
                        elapsed,
                        MONITOR_STALL_THRESHOLD_SECONDS,
                    )

                running_items = list(self._in_flight.items())
                if not running_items:
                    return

                current_tasks = {task for task, _ in running_items}
                tasks_to_log = current_tasks & previous_tasks
                previous_tasks = current_tasks

                for task, item in running_items:
                    if task not in tasks_to_log:
                        continue
                    logger.info(
                        "Still running priority-%d work for %s:%s",
                        item.priority,
                        item.source.id,
                        item.document_id,
                    )
        except asyncio.CancelledError:
            raise
        finally:
            if self._monitor_task is asyncio.current_task():
                self._monitor_task = None
            # Set idle if monitor task completes and there is no queued
            # or running work
            if not self._in_flight and not self._pending:
                self._idle.set()

    def _on_work_done(self, item: _WorkItem, task: asyncio.Task) -> None:
        self._in_flight.pop(task, None)
        if item.dedup_key is not None and self._live.get(item.dedup_key) is item:
            del self._live[item.dedup_key]

        exc = None
        if not task.cancelled():
            exc = task.exception()
        if exc is not None:
            logger.error(
                "priority-%d work failed for %s:%s",
                item.priority,
                item.source.id,
                item.document_id,
                exc_info=exc,
            )
            # The run's own completion recorded the failure (it never
            # retries); a failed target never blocks its parent's
            # readiness or reappears on every restart.
        if not item.future.done():
            if task.cancelled():
                item.future.cancel()
            elif exc is not None:
                item.future.set_exception(exc)
            else:
                item.future.set_result(task.result())

        if self.debug:
            self._append_debug_record(item, task)

        self._wake.set()
        if not self._in_flight and not self._pending:
            self._idle.set()
        if not self._in_flight:
            if self._monitor_task is not None and not self._monitor_task.done():
                self._monitor_task.cancel()

    def _append_debug_record(self, item: _WorkItem, task: asyncio.Task) -> None:
        if task.cancelled():
            outcome = "cancelled"
        elif task.exception() is not None:
            outcome = "error"
        else:
            outcome = "ok"
        record = {
            "collection": item.source.id,
            "document_id": item.document_id,
            "priority": item.priority,
            "outcome": outcome,
        }
        with self._debug_stats_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record))
            handle.write("\n")
            handle.flush()

    def is_idle(self) -> bool:
        """True when no indexer work is queued or running."""
        return not self._in_flight and not self._pending

    async def wait_for_idle(self):
        while True:
            await self._idle.wait()

            if self._monitor_task is not None:
                with suppress(asyncio.CancelledError):
                    await self._monitor_task

            if not self._in_flight:
                return

    async def index_document(self, source, document_id, *, pointer=None):
        """Index one document: chunks, embeddings, subdocuments, and work rows.

        Called as a queued work factory: ``index_document(source,
        document_id, **kwargs)``. When the caller has the handle in hand it
        passes it as ``pointer`` (the process-local cache keeps that cheap);
        otherwise the document is acquired from the source here.
        """
        if pointer is None:
            pointer = await source.fetch_document(document_id)
        embedding_texts: list[str] = []
        embedding_offsets: list[int] = []
        embedding_metadata: list[dict[str, Any]] = []
        semantic_chunk_ids: list[int] = []
        semantic_lengths: list[int] = []
        async for meta, text_list in pointer.get_chunks(
            self.server_config.min_size, self.server_config.max_size
        ):
            plan = self._build_semantic_chunk_plan(
                meta,
                text_list,
                self.server_config.min_size,
                self.server_config.max_size,
            )
            # The first embedding chunk of this semantic chunk is the next
            # global row; every embedding chunk in the chunk points back to it.
            first_order = len(embedding_texts)
            # Denormalized semantic length: the length of the semantic
            # chunk's text, duplicated across every embedding chunk in it.
            semantic_length = len("".join(text_list))
            offset = 0
            for e_text in plan.embedding_chunks:
                embedding_texts.append(e_text)
                embedding_offsets.append(offset)
                embedding_metadata.append(meta)
                offset += len(e_text)
                semantic_chunk_ids.append(first_order)
                semantic_lengths.append(semantic_length)

        batch_embeddings = (
            await self._embed_batch(embedding_texts)
            if embedding_texts
            else []
        )
        if len(batch_embeddings) != len(embedding_texts):
            raise ValueError(
                f"Embedding batch returned {len(batch_embeddings)} vectors for {len(embedding_texts)} chunks"
            )

        all_chunks = []
        for order, (e_text, embedding_offset, e_meta, embedding,
                    semantic_chunk_id, semantic_length) in enumerate(
            zip(embedding_texts, embedding_offsets, embedding_metadata,
                batch_embeddings, semantic_chunk_ids, semantic_lengths,
                strict=True),
        ):
            all_chunks.append(
                DocumentChunk(
                    collection_id=source.id,
                    document_id=pointer.document_id,
                    order=order,
                    chunk_id=f"{pointer.document_id}?c={order}",
                    text=e_text if pointer.save_text else None,
                    embedding=embedding,
                    summary_span=None,
                    semantic_chunk_id=semantic_chunk_id,
                    embedding_offset=embedding_offset,
                    semantic_length=semantic_length,
                    embedding_length=len(e_text),
                    metadata_str=json.dumps(e_meta),
                )
            )

        # Enumerate the immediate subdocuments. Their work entries are
        # published atomically with this document's own rows, and a
        # complete enumeration is what permits reconciling removed
        # children. An enumeration failure propagates through the general
        # failure handling; it never establishes absence.
        child_handles: list[DocumentHandle] = [
            child async for child in pointer.get_sub_documents()
        ]

        metadata_dict = await pointer.get_metadata()
        doc_record = Document(
            collection_id=source.id,
            document_id=pointer.document_id,
            parent_document_id=self._parent_of(pointer.document_id),
            title=metadata_dict.get("title", "Untitled"),
            title_strength=int(metadata_dict.get("title_strength", 0)),
            last_modified=pointer.last_modified,
            summary="",
            embedding=[0.0] * VECTOR_DIMENSIONS,
            keywords=normalize_keywords(metadata_dict.get("keywords", [])),
            metadata_dict={
                key: value
                for key, value in metadata_dict.items()
                if key not in ("title", "title_strength", "keywords", "last_modified")
            },
        )
        # Attach chunks to document; the merge cascades them on insert and
        # replaces the previous chunk set on refresh.
        doc_record.chunks = all_chunks
        # Existing child mtimes are read before the commit so the
        # post-commit scheduling below can skip unchanged children.
        stored_children = await self._direct_child_mtimes(source, pointer.document_id)
        await self._index_document(
            source, doc_record,
            child_ids=[child.document_id for child in child_handles],
        )

        # Post-commit scheduling: reuse the already-enumerated handles
        # (the process-local cache keeps them cheap) through the priority
        # queue, without waiting for child capacity or completion. Failure
        # exclusion applies here as well as to restart work.
        failed_docs = await self._get_failed_documents(source)
        for child in child_handles:
            child_id = child.document_id
            if child_id in failed_docs:
                continue
            stored_mtime = stored_children.get(child_id)
            if stored_mtime is not None and stored_mtime == child.last_modified:
                continue
            self.submit(
                PRIORITY_INDEX,
                self.index_document,
                source=source, document_id=child_id,
                key=(source.id, child_id),
                pointer=child,
            )
        # Indexing complete: this document's own summary inputs may now
        # exist (a summary-only leaf, or freshly ingested chunks).
        self._trigger_document_summary(
            source, pointer.document_id, for_parent=False,
        )

    @staticmethod
    def _parent_of(document_id: str) -> str | None:
        """The parent ID of a collection-local ID, or None for a root.

        The rightmost hierarchy separator (``:``) separates a child from
        its parent; the parent is always an exact ID prefix of the child.
        """
        parent, _, _ = document_id.rpartition(":")
        return parent or None

    async def _direct_child_mtimes(
        self, source: DocumentSource, document_id: str
    ) -> dict[str, datetime]:
        """Stored last_modified values of the direct children with rows."""
        async with self.context.get_session() as session:
            rows = (await session.execute(
                select(Document.document_id, Document.last_modified).where(
                    Document.collection_id == source.id,
                    Document.parent_document_id == document_id,
                )
            )).all()
        return {row[0]: row[1] for row in rows}

    async def summarize_document_chunks(
        self, source: DocumentSource, document_id: str,
        *, system_prompt: str | None = None, trigger_summary: bool = True,
    ) -> bool:
        """Generate (and persist) the document's chunk-span summaries.

        ``system_prompt`` overrides the configured chunk-summary system
        prompt for this run; ``None`` falls back to
        ``chunk_summary_prompt or doc_summary_prompt``. ``trigger_summary``
        controls whether the run schedules the document's own summary as a
        completion trigger; the MCP prompt tools disable it so the caller
        drives document summarization explicitly.
        """
        async with self.context.get_session() as session:
            doc = await session.get(Document, (source.id, document_id))
        if doc is None:
            return False
        expected_mtime = doc.last_modified
        semantic_chunks = await self._reconstruct_semantic_chunks(source, document_id)

        if not semantic_chunks:
            return False

        summary_prompt = (
            system_prompt
            if system_prompt is not None
            else source.config.chunk_summary_prompt or source.config.doc_summary_prompt
        )

        # Plan the summary spans: one per semantic chunk, split only when the
        # semantic chunk exceeds max_to_summarize, and never splitting an
        # embedding chunk. Returns the texts to summarize and each embedding
        # chunk's span index.
        span_texts, chunk_spans = self._plan_summarization_spans(
            semantic_chunks, self.server_config.max_to_summarize
        )

        # Submit across semantic boundaries so the model batcher can stay full.
        summaries = await asyncio.gather(*[
            self._summarize_text(text, summary_prompt) for text in span_texts
        ])
        doc_summaries = [
            ChunkSummary(
                collection_id=source.id,
                document_id=document_id,
                summary_span=offset,
                summary=summary,
            )
            for offset, summary in enumerate(summaries)
        ]

        # Write in a short session after the model work. The row lock makes the
        # mtime read and the write atomic: if a maintenance refresh lands first,
        # we see its new last_modified and skip; if we win, the refresh blocks
        # on the lock and then overwrites with the current content. A stale
        # summary can therefore never be committed.
        async with self.context.get_session() as session:
            doc = await session.get(
                Document, (source.id, document_id),
                options=[selectinload(Document.chunks),
                         selectinload(Document.summaries)],
                with_for_update=True,
            )
            if doc is None or doc.last_modified != expected_mtime:
                return False
            for chunk in doc.chunks:
                span_index = chunk_spans.get(chunk.chunk_id)
                if span_index is not None:
                    chunk.summary_span = span_index
            doc.summaries = doc_summaries
            await session.commit()
        # Span summaries are the document's own summary inputs.
        if trigger_summary:
            self._trigger_document_summary(
                source, document_id, for_parent=False,
            )
        return True

    def summary_length(self, source: DocumentSource) -> int:
        """Size cap below which a doc summary uses the full text instead of
        span summaries. File sources carry it on their source config; other
        sources fall back to the default."""
        source_config = getattr(source, "source_config", None)
        if source_config is not None and hasattr(source_config, "summary_length"):
            return source_config.summary_length
        return DEFAULT_SUMMARY_LENGTH

    def should_summarize_chunks(
        self, source: DocumentSource, total: int, n_semantic_chunks: int,
    ) -> bool:
        """Whether chunk summaries are worth generating for a document, even at
        low priority.

        A doc below FULL_DOCUMENT_LENGTH is served as full inline text by
        fetch, so its chunk summaries are never used. A single semantic chunk
        at or below the summary cap is the whole document (fetch has the text
        and the doc summary has the full text), so a per-chunk summary adds
        nothing. Everything else generates.
        """
        return total >= FULL_DOCUMENT_LENGTH and (
            n_semantic_chunks > 1
            or total > self.summary_length(source)
        )

    async def doc_summary_needs_chunks(
        self, source: DocumentSource, doc: Document,
    ) -> tuple[bool, str | None]:
        """Decide whether the document summary needs span summaries, returning
        the handle's summary alongside the decision.

        The handle probe is invoked once here (it may be expensive), so the
        predicate and any handle summary are produced together. A handle
        summary means no span summaries are needed; otherwise span summaries
        are needed exactly when the document is too large for the full-text
        case. ``doc`` must have its chunks loaded.
        """
        pointer = await source.fetch_document(doc.document_id)
        handle_summary = await pointer.get_document_summary()
        if isinstance(handle_summary, str) and handle_summary:
            return False, handle_summary
        total = sum(
            chunk.semantic_length or 0
            for chunk in doc.chunks
            if chunk.is_semantic_chunk
        )
        if total <= self.summary_length(source):
            return False, None
        return True, None

    async def summarize_document(
        self, source: DocumentSource, document_id: str,
        handle_summary: str | None = None,
        *, system_prompt: str | None = None, trigger_summary: bool = True,
    ) -> bool:
        async with self.context.get_session() as session:
            doc = await session.get(
                Document, (source.id, document_id),
                options=[selectinload(Document.chunks),
                         selectinload(Document.summaries)],
            )
            child_rows = (await session.execute(
                select(Document.document_id, Document.summary).where(
                    Document.collection_id == source.id,
                    Document.parent_document_id == document_id,
                )
            )).all()
        if doc is None:
            return False
        # Tree readiness: descendant work has completed or failed, and
        # available child summaries have been produced. The check is a pure
        # read: it never waits on descendant work, so a not-ready document
        # yields its run (and its capacity) to the queue; the document is
        # left for a completion trigger or a later pass.
        if not await self._summarization_ready(source, document_id):
            return False
        expected_mtime = doc.last_modified
        pointer = await source.fetch_document(document_id)
        metadata_dict = await pointer.get_metadata()

        # Resolve the handle summary: the caller may have already probed it
        # (summarize_results passes it in, avoiding a second probe); otherwise
        # probe here. A handle summary means no span summaries are needed.
        if handle_summary is None:
            needs_chunks, handle_summary = await self.doc_summary_needs_chunks(
                source, doc,
            )
        else:
            needs_chunks = False

        child_summaries = [
            (child_id, child_summary)
            for child_id, child_summary in child_rows
            if child_summary
        ]
        # A handle summary with no subdocs is the doc summary directly, with
        # no second LLM pass over it. Everything else is composed by the LLM
        # from the main-content section -- the handle excerpt, the document's
        # full text, or its span summaries -- and any child summaries below.
        # Span summaries are never composed alongside a handle summary.
        if handle_summary and not child_summaries:
            doc_summary = handle_summary
        else:
            sections: list[str] = []
            if handle_summary:
                # Handles supply a bounded excerpt, not the full text;
                # label it as such.
                sections.append(
                    f"Excerpt of the document's text:\n{handle_summary}"
                )
            elif needs_chunks:
                span_summaries = [s.summary for s in sorted(
                    doc.summaries, key=lambda s: s.summary_span
                ) if s.summary]
                if not span_summaries:
                    # The doc summary depends on span summaries that do not
                    # exist yet; yield and let a later pass complete it. The
                    # readiness check is a read of the stored summaries, never
                    # the queue.
                    return False
                sections.append(
                    "Summaries of parts of the document:\n"
                    + "\n\n".join(span_summaries)
                )
            else:
                full_text = await self.full_text(source, document_id)
                if not full_text:
                    return False
                sections.append(
                    f"Full text of the document:\n{full_text}"
                )
            if child_summaries:
                # Descendant information propagates through immediate-child
                # summaries, not by flattening the whole tree.
                sections.append(
                    "Summaries of subdocuments within the document:\n"
                    + "\n".join(
                        f"{child_id}: {child_summary}"
                        for child_id, child_summary in child_summaries
                    )
                )
            if not sections:
                return False
            effective_prompt = (
                system_prompt
                if system_prompt is not None
                else source.config.doc_summary_prompt
            )
            doc_summary_list = await self.context.llm(
                [[
                    (
                        "system",
                        effective_prompt,
                    ),
                    (
                        "user",
                        "Write no more than two paragraphs to summarize the "
                        "following document:\n\n" + "\n\n".join(sections),
                    ),
                ]]
            )
            doc_summary = doc_summary_list[0]

        # Extract title and keywords from the summary if present.
        summary_lines = doc_summary.splitlines()
        extracted_title: str | None = None
        extracted_keywords: list[str] = []
        filtered_lines: list[str] = []

        for line in summary_lines:
            stripped = line.strip()
            # Check for "title:" line (case-insensitive)
            if stripped.lower().startswith("title:") and extracted_title is None:
                title_part = stripped[6:].strip()  # After "title:"
                if title_part:
                    extracted_title = title_part
                    # Don't include this line in the stored summary
                    continue
            # Extract keywords line
            if stripped.lower().startswith("keywords:"):
                kw_part = stripped[9:].strip() # After "keywords:"
                extracted_keywords = normalize_keywords(kw_part)
                continue
            filtered_lines.append(line)

        # Rebuild the summary without the extracted lines
        final_summary = "\n".join(filtered_lines).strip()

        doc_vector = (await self.context.embedding([final_summary]))[0]

        # Use extracted title if found, otherwise fall back to metadata
        title = extracted_title if extracted_title else metadata_dict.get("title", "Untitled")
        title_strength = 9 if extracted_title else int(metadata_dict.get("title_strength", 0))

        # Write through the loaded document: changed attributes only. The row
        # lock makes the mtime read and the write atomic, so this can never
        # commit a summary for content that is no longer current.
        async with self.context.get_session() as session:
            doc = await session.get(
                Document, (source.id, document_id), with_for_update=True
            )
            if doc is None or doc.last_modified != expected_mtime:
                return False
            doc.title = title
            doc.title_strength = title_strength
            doc.summary = final_summary
            doc.embedding = doc_vector
            doc.keywords = (extracted_keywords if extracted_keywords else
                            normalize_keywords(metadata_dict.get("keywords", [])))
            await session.commit()
        # This summary is now an input to the parent's summary.
        if trigger_summary:
            self._trigger_document_summary(
                source, document_id, for_parent=True,
            )
        return True

    async def _index_document(
        self, source: DocumentSource, doc: Document, child_ids: list[str],
    ) -> None:
        """Persist the prepared document, fully replacing any previous version.

        The document, its own chunk rows, and the ``indexing_work`` entries
        for the enumerated child IDs are committed together. A complete
        enumeration also reconciles removed children: their subtrees and
        work entries are deleted in the same transaction.
        """
        async with self.context.get_session() as session:
            # The transient clobbers the previous version: every field is
            # written, the chunk set is replaced (delete-orphan), and previous
            # chunk summaries are cleared so summarization re-queues.
            doc.summaries = []
            for _ in range(2):
                try:
                    # A refresh may delete a semantic head while its
                    # members still reference it (delete-orphan flush
                    # order); the NO ACTION self-FK forbids that
                    # mid-transaction, so defer it. Both rows leave the
                    # table in this transaction, so commit-time
                    # validation still rejects a real violation.
                    await session.execute(text(
                        "SET CONSTRAINTS fk_document_chunk_semantic DEFERRED"))
                    await session.merge(doc)
                    await self._publish_child_work(
                        session, source.id, doc.document_id, child_ids,
                    )
                    await session.execute(delete(FailedDocument).where(
                        FailedDocument.collection_id == source.id,
                        FailedDocument.document_id == doc.document_id,
                    ))
                    await session.commit()
                    return
                except IntegrityError:
                    # A concurrent index committed this document first; re-merge
                    # the same prepared document so the latest write wins.
                    await session.rollback()
            raise RuntimeError(
                f"Could not index {source.id}:{doc.document_id} after concurrent conflict"
            )

    async def _publish_child_work(
        self, session, collection_id: str, document_id: str, child_ids: list[str],
    ) -> None:
        """Reconcile and publish child work within the parent's transaction.

        Successful enumeration permits deletion: direct children absent from
        the enumeration lose their Document subtrees (the parent FK cascades)
        and their work entries. The document's own pending work is retired,
        and a work entry is (re)published for every discovered child --
        including children with rows or failures, which selection-time
        exclusion handles.
        """
        if child_ids:
            stmt = select(Document.document_id).where(
                Document.collection_id == collection_id,
                Document.parent_document_id == document_id,
                Document.document_id.not_in(child_ids),
            )
        else:
            stmt = select(Document.document_id).where(
                Document.collection_id == collection_id,
                Document.parent_document_id == document_id,
            )
        stale_children = (await session.execute(stmt)).scalars().all()
        if stale_children:
            await session.execute(delete(IndexingWork).where(
                IndexingWork.collection_id == collection_id,
                IndexingWork.document_id.in_(stale_children),
            ))
            # The Document rows; fk_document_parent's ON DELETE CASCADE removes
            # each child's subtree, chunks, summaries, and work entries where
            # it is the parent.
            await session.execute(delete(Document).where(
                Document.collection_id == collection_id,
                Document.document_id.in_(stale_children),
            ))
        # The document's own pending work is complete with this commit.
        await session.execute(delete(IndexingWork).where(
            IndexingWork.collection_id == collection_id,
            IndexingWork.document_id == document_id,
        ))
        for child_id in child_ids:
            await session.merge(IndexingWork(
                collection_id=collection_id,
                document_id=child_id,
                parent_document_id=document_id,
            ))

    async def full_text(self, source: DocumentSource, document_id: str) -> str:
        """Reconstruct the document's full text from its semantic chunks.

        The chunks are read through the source (the byte-to-text boundary), so
        the result matches what fetch_document would serve.
        """
        semantic_chunks = await self._reconstruct_semantic_chunks(
            source, document_id,
        )
        return "".join(chunk.text for chunk in semantic_chunks)

    async def _reconstruct_semantic_chunks(
        self, source: DocumentSource, document_id: str
    ) -> list[ReconstructedSemanticChunk]:
        async with self.context.get_session() as session:
            result = await session.execute(
                select(DocumentChunk).where(
                    DocumentChunk.collection_id == source.id,
                    DocumentChunk.document_id == document_id,
                )
            )
            document_rows = result.scalars().all()

        document_rows.sort(key=lambda row: row.order)

        grouped_rows: dict[int, list[DocumentChunk]] = {}
        for row in document_rows:
            grouped_rows.setdefault(row.semantic_chunk_id, []).append(row)

        semantic_chunks = [
            ReconstructedSemanticChunk(
                rows=rows,
                text=await fetch_chunk(source, rows[0].chunk_id, scope="semantic"),
            )
            for rows in grouped_rows.values()
        ]
        return semantic_chunks

    async def _summarize_text(self, text: str, prompt: str) -> str:
        res = await self.context.llm(
            [[
                ("system", prompt),
                ("user", f"Write no more than three sentences to summarize this chunk:\n\n{text}"),
            ]]
        )
        return res[0]

    def _build_semantic_chunk_plan(
        self,
        metadata: dict[str, Any],
        text_list: list[str],
        min_size: int,
        max_size: int,
    ) -> SemanticChunkPlan:
        return SemanticChunkPlan(
            embedding_chunks=create_embedding_chunks(
                text_list, min_size, max_size
            ),
        )

    def _plan_summarization_spans(
        self,
        semantic_chunks: list[ReconstructedSemanticChunk],
        max_to_summarize: int,
    ) -> tuple[list[str], dict[str, int]]:
        """Plan summary spans and map each embedding chunk to its span.

        A semantic chunk normally yields one span. It is split into several
        spans only when it exceeds max_to_summarize, and the split groups whole
        embedding chunks (ordered by their in-chunk offset) so a single
        embedding chunk is never split across spans. Returns the span texts to
        summarize and a chunk_id -> absolute span index mapping.
        """
        span_texts: list[str] = []
        chunk_by_id: dict[str, int] = {}

        def size_of(group: list[str]) -> int:
            return sum(len(part) for part in group)

        for semantic_chunk in semantic_chunks:
            base = len(span_texts)
            text = semantic_chunk.text
            rows = sorted(
                semantic_chunk.rows,
                key=lambda r: r.embedding_offset,
            )

            # Group whole embedding chunks under the budget; a chunk that
            # alone exceeds the budget becomes its own single span.
            spans: list[list[str]] = []
            current: list[str] = []
            chunk_span: list[int] = []
            for row in rows:
                o = row.embedding_offset
                s = row.embedding_length or 0
                if current and size_of(current) + s > max_to_summarize:
                    spans.append(current)
                    current = []
                current.append(text[o:o + s])
                chunk_span.append(len(spans))
            spans.append(current)

            for group in spans:
                span_texts.append("".join(group))
            for row, gi in zip(rows, chunk_span):
                chunk_by_id[row.chunk_id] = base + gi

        return span_texts, chunk_by_id

    async def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        return await self.context.embedding(texts)

    def _deserialize_metadata(self, metadata_str: str | None) -> dict[str, Any]:
        if metadata_str is None:
            return {}
        if isinstance(metadata_str, dict):
            return metadata_str
        return deserialize_metadata(metadata_str)

async def main():
    parser = argparse.ArgumentParser(
        description="SQLAlchemy PostgreSQL Indexer CLI"
    )
    parser.add_argument("-c", "--config", action="append", default=[],
                        metavar="PATH", help="Config TOML file (repeatable; last wins)")
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"Write per-run completion records to {DEBUG_STATS_FILENAME}",
    )
    parser.add_argument("--index", action="store_true", help="Run chunk indexing")
    parser.add_argument("--maintenance", action="store_true",
                        help="Refresh changed and remove missing indexed documents")
    parser.add_argument(
        "--summarize-chunks", action="store_true", help="Run chunk summarization"
    )
    parser.add_argument(
        "--summarize-documents", action="store_true", help="Run document summarization"
    )
    args = parser.parse_args()
    operation_flags = (
        args.index,
        args.summarize_chunks,
        args.summarize_documents,
        args.maintenance,
    )
    if any(operation_flags):
        run_index = args.index
        run_summarize_chunks = args.summarize_chunks
        run_summarize_documents = args.summarize_documents
    else:
        run_index = True
        run_summarize_chunks = True
        run_summarize_documents = True

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.ERROR)

    ctx = Context.build_context(args.config)
    await ctx.init_db()
    indexer = Indexer(ctx, debug=args.debug)
    await indexer.index_all(
        index=run_index,
        summarize_chunks=run_summarize_chunks,
        summarize_documents=run_summarize_documents,
        maintenance=args.maintenance,
    )
    await indexer.wait_for_idle()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
