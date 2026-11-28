from dataclasses import dataclass, field
import asyncio
from typing import TYPE_CHECKING, AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from mcp_indexer.config import ConfigManager, default_complex_documents
from mcp_indexer.llm import LlmCall, EmbeddingCall
from mcp_indexer.models import Base

# Global registry for DocumentSource plugins
SOURCE_REGISTRY: dict[str, type] = {}

if TYPE_CHECKING:
    from .plugins.base import DocumentSource


@dataclass
class Context:
    """
    Provides shared resources for DocumentSource plugins and the indexer.
    """

    engine: AsyncEngine
    session_factory: sessionmaker[AsyncSession]
    embedding: EmbeddingCall
    llm: LlmCall
    config: ConfigManager
    collections: dict[str, "DocumentSource"] = field(default_factory=dict)
    # Bounds how many complex (pipeline-heavy) document conversions may run
    # at once; the Docling conversion run acquires it. Sized from
    # ServerConfig.complex_documents when the context is built from a
    # config; direct construction defaults to the core count.
    complex_document_semaphore: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(default_complex_documents())
    )

    @staticmethod
    def build_context(config_path: str | list[str]) -> "Context":
        """
        Builds a Context object from a configuration file.
        """
        config_manager = ConfigManager(config_path)
        server_config = config_manager.get_server_config()

        llm_call = LlmCall(
            batch_size=server_config.llm_batch_size,
            max_batch_size=server_config.llm_max_batch_size,
            request_timeout=server_config.llm_request_timeout,
            timeout_retries=server_config.llm_timeout_retries,
            **server_config.llm,
        )
        embedding_config = server_config.embedding.copy()
        if "model_provider" in embedding_config and "provider" not in embedding_config:
            embedding_config["provider"] = embedding_config.pop("model_provider")
        embedding_call = EmbeddingCall(
            batch_size=server_config.embedding_batch_size,
            max_batch_size=server_config.embedding_max_batch_size,
            request_timeout=server_config.embedding_request_timeout,
            timeout_retries=server_config.embedding_timeout_retries,
            **embedding_config,
        )

        # Parse db_uri - supports PostgreSQL connection strings
        db_uri = server_config.db_uri

        # Convert file path to PostgreSQL if it looks like a file path
        if db_uri.startswith("~") or db_uri.startswith("/") or db_uri.startswith("."):
            # This is a file path - assume it's a PostgreSQL database file
            # Expand tilde and convert to PostgreSQL format
            import os
            db_uri = os.path.expanduser(db_uri)
            # Assume it's a PostgreSQL database with pgvector extension
            # Default to localhost:5432 with 'indexer' database
            db_uri = f"postgresql+asyncpg://postgres:postgres@localhost:5432/indexer"

        # Create async engine
        engine = create_async_engine(
            db_uri,
            echo=False,
            pool_pre_ping=True,
        )

        # Create session factory
        session_factory = sessionmaker(
            engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

        ctx = Context(
            engine=engine,
            session_factory=session_factory,
            embedding=embedding_call,
            llm=llm_call,
            config=config_manager,
            complex_document_semaphore=asyncio.Semaphore(
                server_config.complex_documents
            ),
        )

        return ctx

    async def build_collections(self) -> None:
        """
        Builds the collections mapping based on the configuration.
        Raises ValueError if a collection cannot be initialized.
        """
        import mcp_indexer.plugins  # noqa: F401

        reranker = None

        for collection_id in self.config.list_collections():
            col_config = self.config.get_collection_config(collection_id)

            prefix = col_config.source_blob.get("type")
            if not prefix:
                raise ValueError(
                    f"Collection '{collection_id}' is missing 'type' in source_config."
                )

            cls = SOURCE_REGISTRY.get(prefix)
            if not cls:
                raise ValueError(
                    f"No DocumentSource plugin registered for prefix '{prefix}' (collection '{collection_id}')."
                )

            rerank_enabled = col_config.rerank or col_config.rerank_mode != "no"
            if rerank_enabled:
                if reranker is None:
                    from mcp_indexer.rerank import LlamaCppReranker, QwenReranker

                    get_config = getattr(self.config, "get_rerank_config", None)
                    rerank_config = get_config() if get_config is not None else None
                    if rerank_config is None or rerank_config.plugin == "qwen":
                        reranker = QwenReranker()
                    else:
                        get_server_config = getattr(
                            self.config, "get_server_config", None
                        )
                        server_config = (
                            get_server_config() if get_server_config is not None
                            else None
                        )
                        max_size = (
                            server_config.max_size if server_config is not None
                            else None
                        )
                        reranker = LlamaCppReranker(
                            url=rerank_config.url,
                            model=rerank_config.model,
                            command_line=rerank_config.command_line,
                            max_size=max_size,
                            startup_timeout=rerank_config.startup_timeout,
                            request_timeout=rerank_config.request_timeout,
                        )
            source = cls(
                collection_id=collection_id,
                context=self,
                collection_config=col_config,
                reranker=reranker if rerank_enabled else None,
            )
            self.collections[collection_id] = source

    @asynccontextmanager
    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """Get an async database session."""
        async with self.session_factory() as session:
            try:
                yield session
            finally:
                await session.close()

    async def init_db(self) -> None:
        """Initialize the database schema."""
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

        async with self.engine.begin() as conn:
            # Enable pgvector extension
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            # Create all tables
            await conn.run_sync(Base.metadata.create_all)
