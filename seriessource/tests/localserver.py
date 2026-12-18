"""A local plain-HTTP server that answers for any host name, and the https
handler that sends every request to it, without TLS: the code under test
still sees `https://data.example.org/...` URLs, their hosts and redirects.

`install(port)` points seriessource at a server on `port`; a test process
started with `python -c` can call it too (the concurrency test does).
"""

from __future__ import annotations

import functools
import http.client
import http.server
import json
import socket
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Seen:
    method: str
    host: str
    path: str
    headers: dict[str, str]
    form: dict[str, str]


@dataclass
class Reply:
    status: int = 200
    body: bytes | dict | list = b""
    headers: dict[str, str] = field(default_factory=dict)
    delay: float = 0.0  # seconds before answering


Route = Callable[[Seen], Reply]


class _LocalConnection(http.client.HTTPConnection):
    def __init__(self, host: str, *, local_port: int, timeout: Any = None, **_tls: Any) -> None:
        super().__init__(host, timeout=timeout)
        self._local_port = local_port

    def connect(self) -> None:
        self.sock = socket.create_connection(("127.0.0.1", self._local_port), self.timeout)


class LocalHandler(urllib.request.HTTPSHandler):
    """Speaks plain HTTP to the local server for every https URL."""

    def __init__(self, port: int) -> None:
        super().__init__()
        self._port = port

    def https_open(self, req):  # type: ignore[override]
        return self.do_open(functools.partial(_LocalConnection, local_port=self._port), req)


def install(port: int) -> None:
    from seriessource import _web

    _web.https_handler_factory = lambda: LocalHandler(port)


class LocalServer:
    def __init__(self) -> None:
        self.routes: dict[tuple[str, str, str], Route | Reply] = {}
        self.seen: list[Seen] = []
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def route(self, method: str, url: str, reply: Route | Reply) -> None:
        parts = urllib.parse.urlsplit(url)
        self.routes[(method, parts.hostname or "", parts.path)] = reply

    def requests_to(self, path: str) -> list[Seen]:
        return [seen for seen in self.seen if seen.path == path]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _handler(server: LocalServer) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _serve(self, method: str) -> None:
            parts = urllib.parse.urlsplit(self.path)
            host = (self.headers.get("Host") or "").split(":")[0].lower()
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            form = dict(urllib.parse.parse_qsl(raw.decode("ascii"))) if raw else {}
            seen = Seen(method, host, parts.path, dict(self.headers.items()), form)
            server.seen.append(seen)
            route = server.routes.get((method, host, parts.path))
            reply = Reply(404, b"not here") if route is None else route(seen) if callable(route) else route
            time.sleep(reply.delay)
            body = reply.body
            headers = dict(reply.headers)
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
                headers.setdefault("Content-Type", "application/json")
            headers.setdefault("Content-Length", str(len(body)))
            self.send_response(reply.status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def do_GET(self) -> None:
            self._serve("GET")

        def do_POST(self) -> None:
            self._serve("POST")

    return Handler
