"""Tests for the prompt-focused MCP tools (prompt_tools).

These exercise the four core functions against a real FileSource and a
recording fake LLM, so the key behavior -- that the caller-supplied system
prompt actually reaches the model in place of the configured prompts -- is
verified, not assumed. The final test checks the MCP tool registration and
that extract_text's description carries the human-only guardrail.
"""
import pytest
from datetime import datetime, timezone
from types import SimpleNamespace
from sqlalchemy import select, update

from mcp_indexer import prompt_tools
from mcp_indexer.config import CollectionConfig, ServerConfig
from mcp_indexer.context import Context
from mcp_indexer.indexer import Indexer
from mcp_indexer.llm import VECTOR_DIMENSIONS
from mcp_indexer.models import ChunkSummary, Document
from mcp_indexer.plugins.file_source import FileSource


class RecordingLlm:
    """A fake LLM that records every prompt and returns a fixed summary.

    Each call records the inner prompt (a list of (role, content) tuples), so
    tests can assert which system prompt reached the model.
    """

    def __init__(self):
        self.calls = []

    async def __call__(self, prompts):
        for prompt in prompts:
            self.calls.append(list(prompt))
        return ["LLM SUMMARY" for _ in prompts]


class FakeEmbedding:
    def __init__(self):
        self.calls = []

    def _embed(self, text):
        lowered = text.lower()
        vector = [0.0] * VECTOR_DIMENSIONS
        vector[0] = float(lowered.count("alpha"))
        vector[2] = float(len(lowered))
        return vector

    async def __call__(self, texts):
        self.calls.append(list(texts))
        return [self._embed(text) for text in texts]


class FakeConfigManager:
    def __init__(self, collection_config, server_config):
        self.collection_config = collection_config
        self.server_config = server_config

    def get_collection_config(self, collection_id):
        assert collection_id == self.collection_config.collection_id
        return self.collection_config

    def get_server_config(self):
        return self.server_config

    def list_collections(self):
        return [self.collection_config.collection_id]


def make_setup(test_context, tmp_path, *, summary_length=100):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    collection_config = CollectionConfig.model_validate({
        "collection_id": "notes",
        "tool_prefix": "notes",
        "description": "Test notes collection",
        "doc_summary_prompt": "CONFIG DOC PROMPT",
        "chunk_summary_prompt": "CONFIG CHUNK PROMPT",
        "source_blob": {
            "type": "file",
            "directory": str(docs_dir),
            "summary_length": summary_length,
        },
    })
    server_config = ServerConfig.model_validate({
        "db_uri": "postgresql://test",
        "min_size": 10,
        "max_size": 1000,
    })
    config_manager = FakeConfigManager(collection_config, server_config)
    llm = RecordingLlm()
    context = Context(
        engine=test_context.engine,
        session_factory=test_context.session_factory,
        embedding=FakeEmbedding(),
        llm=llm,
        config=config_manager,
    )
    source = FileSource("notes", context=context, collection_config=collection_config)
    context.collections["notes"] = source
    indexer = Indexer(context)
    return context, indexer, source, llm, docs_dir


async def index_doc(indexer, source, document_id):
    """Index one document and drain the queue so its chunk rows are committed."""
    await indexer.ensure_document_indexed(source, document_id)
    await indexer.wait_for_idle()


def system_prompts(llm):
    return [c[0][1] for c in llm.calls if c and c[0][0] == "system"]


@pytest.mark.asyncio
async def test_doc_info_reports_full_text_mode_and_path(test_context, tmp_path):
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    (docs_dir / "small.txt").write_text("A small note about the sky.")
    await index_doc(indexer, source, "small.txt")

    result = await prompt_tools.core_doc_info(
        context=context, indexer=indexer, prefixed_document_id="notes:small.txt",
    )
    assert result["document_id"] == "notes:small.txt"
    assert result["summary_mode"] == prompt_tools.SUMMARY_MODE_FULL_TEXT
    assert result["total_semantic_length"] <= 100
    assert result["handle_summary"] is None
    assert result["path"] == str(docs_dir / "small.txt")
    assert "summarize_document" in result["summary_mode_description"]


@pytest.mark.asyncio
async def test_doc_info_reports_chunk_mode(test_context, tmp_path):
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    (docs_dir / "large.txt").write_text("Word " * 60)  # ~300 chars > 100
    await index_doc(indexer, source, "large.txt")

    result = await prompt_tools.core_doc_info(
        context=context, indexer=indexer, prefixed_document_id="notes:large.txt",
    )
    assert result["summary_mode"] == prompt_tools.SUMMARY_MODE_CHUNK
    assert result["total_semantic_length"] > 100
    assert result["summary_length"] == 100
    assert "summarize_chunks" in result["summary_mode_description"]


@pytest.mark.asyncio
async def test_doc_info_reports_plugin_mode(test_context, tmp_path, monkeypatch):
    from mcp_indexer.plugins import text_document

    async def structural_summary(self):
        return "A structural lead summary"

    monkeypatch.setattr(
        text_document.TextDocument, "get_document_summary", structural_summary,
    )
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    (docs_dir / "wiki.txt").write_text("Some lead text here.")
    await index_doc(indexer, source, "wiki.txt")

    result = await prompt_tools.core_doc_info(
        context=context, indexer=indexer, prefixed_document_id="notes:wiki.txt",
    )
    assert result["summary_mode"] == prompt_tools.SUMMARY_MODE_PLUGIN
    assert result["handle_summary"] == "A structural lead summary"


@pytest.mark.asyncio
async def test_doc_info_unknown_document_raises(test_context, tmp_path):
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    with pytest.raises(LookupError):
        await prompt_tools.core_doc_info(
            context=context, indexer=indexer,
            prefixed_document_id="notes:absent.txt",
        )


@pytest.mark.asyncio
async def test_summarize_chunks_uses_custom_prompt_and_persists(test_context, tmp_path):
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    (docs_dir / "doc.txt").write_text("Section content. " * 20)  # > 100 -> chunk mode
    await index_doc(indexer, source, "doc.txt")
    llm.calls.clear()

    result = await prompt_tools.core_summarize_chunks(
        context=context, indexer=indexer,
        prefixed_document_id="notes:doc.txt",
        system_prompt="CUSTOM CHUNK PROMPT",
    )
    assert "CUSTOM CHUNK PROMPT" in system_prompts(llm)
    assert "CONFIG CHUNK PROMPT" not in system_prompts(llm)
    assert result["document_id"] == "notes:doc.txt"
    assert result["summary_spans"], "expected at least one summary span"
    for span in result["summary_spans"]:
        assert span["summary"] == "LLM SUMMARY"
        assert span["chunks"], "each span should cover at least one chunk"

    async with context.get_session() as session:
        stored = (await session.execute(
            select(ChunkSummary).order_by(ChunkSummary.summary_span)
        )).scalars().all()
    assert [s.summary for s in stored] == [s["summary"] for s in result["summary_spans"]]
    assert all(s.summary == "LLM SUMMARY" for s in stored)


@pytest.mark.asyncio
async def test_summarize_document_uses_custom_prompt_and_persists(test_context, tmp_path):
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    (docs_dir / "small.txt").write_text("A small note about the sky.")
    await index_doc(indexer, source, "small.txt")
    llm.calls.clear()

    result = await prompt_tools.core_summarize_document(
        context=context, indexer=indexer,
        prefixed_document_id="notes:small.txt",
        system_prompt="CUSTOM DOC PROMPT",
    )
    assert result["updated"] is True
    assert result["summary"] == "LLM SUMMARY"
    assert "CUSTOM DOC PROMPT" in system_prompts(llm)
    assert "CONFIG DOC PROMPT" not in system_prompts(llm)

    async with context.get_session() as session:
        doc = (await session.execute(
            select(Document).where(
                Document.collection_id == "notes",
                Document.document_id == "small.txt",
            )
        )).scalar_one()
    assert doc.summary == "LLM SUMMARY"


@pytest.mark.asyncio
async def test_summarize_document_not_ready_until_children_summarized(test_context, tmp_path):
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    (docs_dir / "parent.txt").write_text("Parent content about the moon.")
    await index_doc(indexer, source, "parent.txt")

    # An unsummarized child row makes the parent not summarized-ready.
    async with context.get_session() as session:
        await session.merge(Document(
            collection_id="notes", document_id="parent.txt:child",
            parent_document_id="parent.txt", title="Child", title_strength=5,
            embedding=[0.0] * VECTOR_DIMENSIONS, keywords=[], summary="",
            last_modified=datetime.now(timezone.utc),
        ))
        await session.commit()
    llm.calls.clear()

    result = await prompt_tools.core_summarize_document(
        context=context, indexer=indexer,
        prefixed_document_id="notes:parent.txt",
        system_prompt="CUSTOM DOC PROMPT",
    )
    assert result["updated"] is False
    assert "note" in result

    # Summarizing the child unblocks the parent.
    async with context.get_session() as session:
        await session.execute(update(Document).where(
            Document.document_id == "parent.txt:child",
        ).values(summary="Child summary"))
        await session.commit()
    llm.calls.clear()

    result = await prompt_tools.core_summarize_document(
        context=context, indexer=indexer,
        prefixed_document_id="notes:parent.txt",
        system_prompt="CUSTOM DOC PROMPT",
    )
    assert result["updated"] is True
    assert "CUSTOM DOC PROMPT" in system_prompts(llm)


@pytest.mark.asyncio
async def test_extract_text_writes_stored_full_text(test_context, tmp_path):
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    content = "The quick brown fox jumps over the lazy dog." * 5
    (docs_dir / "fox.txt").write_text(content)
    await index_doc(indexer, source, "fox.txt")

    out = tmp_path / "out" / "fox.txt"
    result = await prompt_tools.core_extract_text(
        context=context, indexer=indexer,
        prefixed_document_id="notes:fox.txt",
        file_path=str(out),
    )
    assert result["document_id"] == "notes:fox.txt"
    assert result["path"] == str(out)
    assert out.read_text(encoding="utf-8") == content
    assert result["chars"] == len(content)
    assert result["bytes"] == len(content.encode("utf-8"))


@pytest.mark.asyncio
async def test_build_prompt_tools_registers_tools(test_context, tmp_path):
    context, indexer, source, llm, docs_dir = make_setup(test_context, tmp_path)
    registered = {}

    class Server:
        def tool(self, *, name, **kwargs):
            def register(function):
                registered[name] = {"fn": function, "desc": kwargs.get("description", "")}
                return function
            return register

    prompt_tools.build_prompt_tools(
        Server(), context=context, collection_id="notes", indexer=indexer,
    )
    assert set(registered) == {
        "notes_doc_info",
        "notes_summarize_chunks",
        "notes_summarize_document",
        "notes_extract_text",
    }
    # extract_text must advertise the human-only guardrail.
    assert "human" in registered["notes_extract_text"]["desc"].lower()
    assert "explicitly" in registered["notes_extract_text"]["desc"].lower()

    # doc_info routes through the registered tool to the core function.
    (docs_dir / "small.txt").write_text("A note.")
    await index_doc(indexer, source, "small.txt")
    result = await registered["notes_doc_info"]["fn"]("notes:small.txt")
    assert result["summary_mode"] == prompt_tools.SUMMARY_MODE_FULL_TEXT
