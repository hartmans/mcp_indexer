from __future__ import annotations

import argparse
import asyncio
import logging
import os
import socket
import time
from contextlib import suppress
from typing import Literal

from mcp.server.mcpserver import MCPServer

from .context import Context
from .indexer import Indexer
from .server_tools import _create_server, build_all_tools

logger = logging.getLogger(__name__)

# Grace period for in-flight requests and held-open streams on shutdown.
SHUTDOWN_GRACE_SECONDS = 5.0
IDLE_POLL_INTERVAL_SECONDS = 0.5


async def _build_server(
    config_path: str | list[str],
    *,
    prompt_tools: bool = False,
) -> tuple[MCPServer, Indexer]:
    context = Context.build_context(config_path)
    await context.build_collections()
    mcp = _create_server()
    indexer = Indexer(context)
    build_all_tools(mcp, context=context, indexer=indexer, prompt_tools=prompt_tools)
    return mcp, indexer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the MCP document indexer server")
    parser.add_argument(
        "-c",
        "--config",
        action="append",
        default=[],
        metavar="PATH",
        help="Config TOML file (repeatable; last wins)",
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="Host to bind the HTTP MCP server to (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Run as a streamable HTTP MCP server on this port instead of stdio",
    )
    parser.add_argument(
        "--socket-activation",
        action="store_true",
        help="Serve streamable HTTP on the listening socket passed by systemd "
             "(LISTEN_PID/LISTEN_FDS)",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Exit after this many seconds with no requests and no pending "
             "indexer work (streamable HTTP only)",
    )
    parser.add_argument(
        "--prompt-tools",
        action="store_true",
        help="Expose the summary prompt tools (doc_info, summarize_chunks, "
             "summarize_document, and extract_text) for each collection",
    )
    return parser


def _transport_for_args(args: argparse.Namespace) -> Literal["stdio", "streamable-http"]:
    if args.port is not None or args.socket_activation:
        return "streamable-http"
    return "stdio"


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.socket_activation and args.port is not None:
        parser.error("--socket-activation and --port cannot be combined")
    if args.idle_timeout is not None:
        if _transport_for_args(args) == "stdio":
            parser.error(
                "--idle-timeout requires streamable HTTP (--port or --socket-activation)"
            )
        if args.idle_timeout <= 0:
            parser.error("--idle-timeout must be positive")


def _listen_sockets() -> list[socket.socket]:
    """The listening sockets passed by systemd socket activation."""
    pid = os.environ.get("LISTEN_PID")
    fds = os.environ.get("LISTEN_FDS")
    if pid is None or fds is None:
        raise RuntimeError(
            "socket activation requires LISTEN_PID and LISTEN_FDS in the environment"
        )
    try:
        pid_value = int(pid)
        count = int(fds)
    except ValueError as exc:
        raise RuntimeError("LISTEN_PID and LISTEN_FDS must be integers") from exc
    if pid_value != os.getpid():
        raise RuntimeError(
            f"LISTEN_PID {pid_value} does not match this process ({os.getpid()})"
        )
    if count < 1:
        raise RuntimeError("LISTEN_FDS must be at least 1")
    sockets = [socket.socket(fileno=3 + index) for index in range(count)]
    for name in ("LISTEN_PID", "LISTEN_FDS", "LISTEN_FDNAMES"):
        os.environ.pop(name, None)
    return sockets


class RequestTracker:
    """Tracks in-flight HTTP requests and last activity for idle detection.

    GET requests (the streamable HTTP SSE stream) count as activity when they
    arrive but are not in-flight work, so a client holding a connection open
    does not prevent idle shutdown.
    """

    def __init__(self) -> None:
        self.active = 0
        self.last_activity = time.monotonic()

    def request_started(self, method: str) -> None:
        self.last_activity = time.monotonic()
        if method != "GET":
            self.active += 1

    def request_finished(self, method: str) -> None:
        self.last_activity = time.monotonic()
        if method != "GET":
            self.active -= 1


def _tracked_app(app, tracker: RequestTracker):
    async def tracked(scope, receive, send):
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        method = scope.get("method", "")
        tracker.request_started(method)
        try:
            await app(scope, receive, send)
        finally:
            tracker.request_finished(method)

    return tracked


async def _idle_monitor(
    server,
    indexer: Indexer,
    tracker: RequestTracker,
    idle_timeout: float,
    *,
    interval: float = IDLE_POLL_INTERVAL_SECONDS,
) -> None:
    idle_since: float | None = None
    while True:
        await asyncio.sleep(interval)
        now = time.monotonic()
        if tracker.active > 0 or not indexer.is_idle():
            idle_since = None
            continue
        if idle_since is None or tracker.last_activity > idle_since:
            idle_since = now
        if now - idle_since >= idle_timeout:
            logger.info("Server idle for %.1f seconds; shutting down", now - idle_since)
            server.should_exit = True
            return


async def _serve_http(
    mcp: MCPServer,
    indexer: Indexer,
    args: argparse.Namespace,
    *,
    sockets: list[socket.socket] | None = None,
) -> None:
    import uvicorn

    if sockets is None and args.socket_activation:
        sockets = _listen_sockets()
    app = mcp.streamable_http_app(host=args.host)
    tracker = RequestTracker()
    config = uvicorn.Config(
        _tracked_app(app, tracker),
        host=args.host,
        port=args.port or 0,
        log_level=mcp.settings.log_level.lower(),
        timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS,
    )
    server = uvicorn.Server(config)
    monitor = None
    if args.idle_timeout is not None:
        monitor = asyncio.create_task(
            _idle_monitor(server, indexer, tracker, args.idle_timeout)
        )
    try:
        await server.serve(sockets=sockets)
    finally:
        if monitor is not None:
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor


async def _run_http(args: argparse.Namespace) -> None:
    mcp, indexer = await _build_server(args.config, prompt_tools=args.prompt_tools)
    await _serve_http(mcp, indexer, args)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = _build_parser()
    args = parser.parse_args()
    _validate_args(parser, args)
    transport = _transport_for_args(args)
    if transport == "stdio":
        mcp, _ = asyncio.run(_build_server(args.config, prompt_tools=args.prompt_tools))
        mcp.run(transport="stdio")
    else:
        asyncio.run(_run_http(args))


if __name__ == "__main__":
    main()
