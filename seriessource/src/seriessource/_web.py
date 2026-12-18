"""What downloads and sign-in share: hosts, origins, and https openers
(doc/seriessource.md, section 5.5)."""

from __future__ import annotations

import re
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Callable
from urllib.parse import urlsplit

USER_AGENT = "seriessource"
TIMEOUT_SECONDS = 30


def ascii_host(host: str | None) -> str:
    """A host as compared and stored: lower case, no trailing dot, an IDN as
    punycode; "" if it is not one."""
    host = (host or "").strip().rstrip(".").lower()
    if not host:
        return ""
    try:
        host.encode("ascii")
        return host
    except UnicodeEncodeError:
        pass
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return ""


def host_of(url: str) -> str:
    return ascii_host(urlsplit(url).hostname)


def normalize_host(text: str) -> str | None:
    """A host from text, a bare host or a URL to take it from; None if it is
    not one."""
    text = text.strip()
    if "://" in text:
        text = urlsplit(text).hostname or ""
    text = ascii_host(text)
    if not text or not re.fullmatch(r"[a-z0-9.-]+", text) or ".." in text or text.startswith((".", "-")):
        return None
    return text


def origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    try:
        port = parts.port
    except ValueError:
        port = None
    return scheme, ascii_host(parts.hostname), port or {"https": 443, "http": 80}.get(scheme, 0)


def is_https(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme.lower() == "https" and bool(parts.hostname) and not (parts.username or parts.password)


def _default_https_handler() -> urllib.request.HTTPSHandler:
    return urllib.request.HTTPSHandler(context=ssl.create_default_context())


# How https is spoken. Tests replace it with a handler that sends every
# request to a local server; nothing else should.
https_handler_factory: Callable[[], urllib.request.HTTPSHandler] = _default_https_handler


class _NoPlainHttp(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        raise urllib.error.URLError(f"refused {req.full_url}: only https is allowed")


def build_opener(redirects: urllib.request.BaseHandler) -> urllib.request.OpenerDirector:
    """An opener that speaks https only, with the redirect rules given."""
    return urllib.request.build_opener(https_handler_factory(), _NoPlainHttp(), redirects)


# Replaceable in tests.
clock: Callable[[], float] = time.monotonic
sleep: Callable[[float], None] = time.sleep


def wait(seconds: float, cancelled: Callable[[], bool] | None) -> bool:
    """Waits `seconds`, polling `cancelled` every quarter second; True if it
    said so."""
    waited = 0.0
    while waited < seconds:
        if cancelled is not None and cancelled():
            return True
        step = min(0.25, seconds - waited)
        sleep(step)
        waited += step
    return cancelled is not None and cancelled()
