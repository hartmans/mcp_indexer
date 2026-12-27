import argparse
import asyncio
import os
import socket
from types import SimpleNamespace

import pytest

from mcp_indexer import server as module
from mcp_indexer.server import (
    RequestTracker,
    _build_parser,
    _idle_monitor,
    _listen_sockets,
    _serve_http,
    _transport_for_args,
    _validate_args,
)


class FakeIndexer:
    def __init__(self, *, idle: bool = True):
        self.idle = idle

    def is_idle(self) -> bool:
        return self.idle


def test_build_parser_defaults_host_to_localhost_and_stdio():
    args = _build_parser().parse_args(["--config", "config.toml"])

    assert args.config == ["config.toml"]
    assert args.host == "localhost"
    assert args.port is None
    assert args.socket_activation is False
    assert args.idle_timeout is None


def test_build_parser_accepts_host_and_port():
    args = _build_parser().parse_args(
        ["--config", "config.toml", "--host", "0.0.0.0", "--port", "8123"]
    )

    assert args.host == "0.0.0.0"
    assert args.port == 8123


def test_build_parser_accepts_socket_activation_and_idle_timeout():
    args = _build_parser().parse_args(
        ["--socket-activation", "--idle-timeout", "12.5"]
    )

    assert args.socket_activation is True
    assert args.idle_timeout == 12.5


def test_transport_switches_to_streamable_http_when_port_is_specified():
    assert _transport_for_args(
        argparse.Namespace(port=None, socket_activation=False)
    ) == "stdio"
    assert _transport_for_args(
        argparse.Namespace(port=8123, socket_activation=False)
    ) == "streamable-http"
    assert _transport_for_args(
        argparse.Namespace(port=None, socket_activation=True)
    ) == "streamable-http"


def test_validate_args_rejects_socket_activation_with_port():
    parser = _build_parser()
    args = parser.parse_args(["--socket-activation", "--port", "8123"])
    with pytest.raises(SystemExit):
        _validate_args(parser, args)


def test_validate_args_rejects_idle_timeout_with_stdio():
    parser = _build_parser()
    args = parser.parse_args(["--idle-timeout", "5"])
    with pytest.raises(SystemExit):
        _validate_args(parser, args)


def test_validate_args_rejects_nonpositive_idle_timeout():
    parser = _build_parser()
    args = parser.parse_args(["--port", "8123", "--idle-timeout", "0"])
    with pytest.raises(SystemExit):
        _validate_args(parser, args)


def test_validate_args_accepts_socket_activation_with_idle_timeout():
    parser = _build_parser()
    args = parser.parse_args(["--socket-activation", "--idle-timeout", "5"])
    _validate_args(parser, args)


def test_listen_sockets_wraps_systemd_fds(monkeypatch):
    created = []

    class FakeSocket:
        def __init__(self, *, fileno):
            created.append(fileno)

    monkeypatch.setattr(module.socket, "socket", FakeSocket)
    monkeypatch.setenv("LISTEN_PID", str(os.getpid()))
    monkeypatch.setenv("LISTEN_FDS", "2")
    monkeypatch.setenv("LISTEN_FDNAMES", "a:b")

    sockets = _listen_sockets()

    assert created == [3, 4]
    assert len(sockets) == 2
    assert "LISTEN_PID" not in os.environ
    assert "LISTEN_FDS" not in os.environ
    assert "LISTEN_FDNAMES" not in os.environ


def test_listen_sockets_requires_environment(monkeypatch):
    monkeypatch.delenv("LISTEN_PID", raising=False)
    monkeypatch.delenv("LISTEN_FDS", raising=False)
    with pytest.raises(RuntimeError):
        _listen_sockets()


def test_listen_sockets_rejects_foreign_pid(monkeypatch):
    monkeypatch.setenv("LISTEN_PID", str(os.getpid() + 1))
    monkeypatch.setenv("LISTEN_FDS", "1")
    with pytest.raises(RuntimeError):
        _listen_sockets()


def test_listen_sockets_rejects_empty_fd_set(monkeypatch):
    monkeypatch.setenv("LISTEN_PID", str(os.getpid()))
    monkeypatch.setenv("LISTEN_FDS", "0")
    with pytest.raises(RuntimeError):
        _listen_sockets()


def test_request_tracker_does_not_count_get_as_active():
    tracker = RequestTracker()
    tracker.request_started("GET")
    assert tracker.active == 0
    tracker.request_started("POST")
    assert tracker.active == 1
    tracker.request_finished("POST")
    assert tracker.active == 0
    tracker.request_finished("GET")
    assert tracker.active == 0


async def test_idle_monitor_waits_for_indexer_idle():
    server = SimpleNamespace(should_exit=False)
    tracker = RequestTracker()
    indexer = FakeIndexer(idle=False)
    task = asyncio.create_task(
        _idle_monitor(server, indexer, tracker, 0.1, interval=0.01)
    )
    await asyncio.sleep(0.3)
    assert not server.should_exit
    indexer.idle = True
    await asyncio.wait_for(task, timeout=2)
    assert server.should_exit


async def test_idle_monitor_resets_clock_on_request_activity():
    server = SimpleNamespace(should_exit=False)
    tracker = RequestTracker()
    indexer = FakeIndexer(idle=True)
    task = asyncio.create_task(
        _idle_monitor(server, indexer, tracker, 0.5, interval=0.01)
    )
    await asyncio.sleep(0.3)
    tracker.request_started("POST")
    tracker.request_finished("POST")
    await asyncio.sleep(0.3)
    assert not server.should_exit
    await asyncio.wait_for(task, timeout=2)
    assert server.should_exit


async def test_serve_http_idle_timeout_exits_with_held_open_connection():
    mcp = module._create_server()
    mcp.settings.log_level = "WARNING"
    indexer = FakeIndexer(idle=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    port = sock.getsockname()[1]
    args = argparse.Namespace(
        host="localhost", port=None, socket_activation=False, idle_timeout=0.3
    )
    serve_task = asyncio.create_task(_serve_http(mcp, indexer, args, sockets=[sock]))
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        await asyncio.wait_for(serve_task, timeout=10)
    finally:
        writer.close()
        await writer.wait_closed()
        reader.feed_eof()
    assert serve_task.done() and serve_task.exception() is None
