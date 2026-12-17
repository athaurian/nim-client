"""Concurrency-limited client for the NVIDIA hosted NIM API.

``httpx.Client`` request calls are thread-safe, and a semaphore caps how many
requests run at once. Do not call ``close()`` while requests are in flight.
The cap is stated on :class:`NimClient`.

The hosted API is OpenAI-compatible, so a chat request is a POST to
``/chat/completions`` with a model name and a list of messages. Images travel
as base64 data URLs inside the message content, and document parsing uses the
multipart parse endpoint.

The client does no caching. Content-addressed caching stays at stage level
in the cascade, so reruns are governed by stage cache keys.

The client is shared with the evaluation harness, which imports it instead of
keeping its own copy.
"""

from __future__ import annotations

import base64
import json
import math
import random
import re
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urljoin, urlparse

import httpx
from json_repair import repair_json

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_RETRYABLE_EXCEPTIONS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_FENCE_JSON = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)
DEFAULT_PARSE_URL = (
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"
)
_PARSE_HOSTS = frozenset({"ai.api.nvidia.com", "integrate.api.nvidia.com"})
_SUFFIX_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
_SUPPORTED_MIME = frozenset(_SUFFIX_MIME.values())
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _shorten(value: object, limit: int = 500) -> str:
    """Return a repr of *value* truncated to about *limit* characters."""
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


class NimError(RuntimeError):
    """Raised when the NIM API cannot complete a request."""


@dataclass(frozen=True)
class ChatReply:
    """One chat completion with the reply text, model, and token usage.

    ``model`` and ``usage`` stay None when the API response omits them, so
    downstream reports include only fields the API sent.
    """

    content: str
    model: str | None = None
    usage: dict[str, Any] | None = None


class DocumentClient(Protocol):
    """The client methods the stages need, so tests can pass a fake."""

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> str: ...

    def parse_page(
        self,
        image: Path,
        *,
        parse_url: str = "",
        max_output_tokens: int = 8192,
    ) -> str: ...


def _mime(path: Path) -> str:
    """Return the MIME type for a supported image suffix.

    Only PNG and JPEG are supported, matching the rendered-page callers.
    Any other suffix raises :class:`NimError` instead of being silently
    labelled as JPEG.
    """
    suffix = path.suffix.lower()
    mime = _SUFFIX_MIME.get(suffix)
    if mime is None:
        supported = ", ".join(sorted(_SUFFIX_MIME))
        raise NimError(
            f"unsupported image type '{suffix or '(none)'}' for '{path.name}': "
            f"supported suffixes are {supported}"
        )
    return mime


def image_part_data(data: bytes, mime: str = "image/png") -> dict[str, Any]:
    """Build an OpenAI-style image content part from raw bytes.

    *mime* must be ``image/png`` or ``image/jpeg``. Other values raise
    :class:`NimError`.
    """
    if mime not in _SUPPORTED_MIME:
        raise NimError(f"unsupported image MIME type '{mime}'")
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def image_part(path: Path) -> dict[str, Any]:
    """Build an image content part from a file, by extension.

    Supports ``.png``, ``.jpg``, and ``.jpeg`` only. Other suffixes raise
    :class:`NimError` through :func:`_mime`.
    """
    return image_part_data(path.read_bytes(), _mime(path))


def text_part(text: str) -> dict[str, Any]:
    """Build a text content part."""
    return {"type": "text", "text": text}


@dataclass(frozen=True)
class ParseOutcome:
    """Result of :func:`parse_json_reply_detailed`.

    ``repaired`` is true only when the repair path produced the value.
    ``source`` is ``whole``, ``fence``, or ``repair``.
    """

    value: Any
    repaired: bool = False
    source: str = "whole"


def _parse_json_reply(
    text: str, on_repair: Callable[[str], None] | None = None
) -> ParseOutcome:
    if not isinstance(text, str):
        raise NimError(f"model reply must be a string, got {type(text).__name__}")
    candidates: list[tuple[str, str]] = []
    stripped = text.strip()
    if stripped:
        candidates.append((stripped, "whole"))
    for pattern in (_FENCE_JSON, _FENCE):
        fence = pattern.search(text)
        if fence:
            body = fence.group(1).strip()
            if body and all(body != candidate for candidate, _src in candidates):
                candidates.append((body, "fence"))
    for candidate, source in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, (dict, list)):
            return ParseOutcome(value=value, repaired=False, source=source)
    if not candidates:
        raise NimError(f"no JSON found in model reply: {text[:200]}")
    if on_repair is not None:
        on_repair(_shorten(text, 500))
    value = repair_json(candidates[-1][0], return_objects=True)
    if not isinstance(value, (dict, list)):
        raise NimError(f"no JSON found in model reply: {text[:200]}")
    return ParseOutcome(value=value, repaired=True, source="repair")


def parse_json_reply_detailed(
    text: str, *, on_repair: Callable[[str], None] | None = None
) -> ParseOutcome:
    """Parse a reply and report whether repair produced the value.

    ``on_repair`` receives a truncated repr of the reply when the repair
    path runs. The default is no callback. Callers that need the repair
    flag should use this function instead of :func:`parse_json_reply`.
    """
    return _parse_json_reply(text, on_repair)


def parse_json_reply(
    text: str, *, on_repair: Callable[[str], None] | None = None
) -> Any:
    """Parse a model reply as a JSON object or list.

    The whole reply is tried first, then a ``json`` fence, then any fence.
    Repair is the last resort. Every path must produce an object or a list.
    A scalar result is rejected instead of being returned as a successful
    parse. A repaired value is indistinguishable in the return type, so
    callers that must flag repairs should use
    :func:`parse_json_reply_detailed` or pass ``on_repair`` here. Non-string
    input raises :class:`NimError`.
    """
    return _parse_json_reply(text, on_repair).value


def _response_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        detail = response.text[:500]
        raise NimError(
            f"response is not JSON (status {response.status_code}): {detail}"
        ) from exc


class NimClient:
    """NVIDIA hosted NIM client with a concurrency cap and transient retries.

    Covers chat completions (:meth:`chat`), model listing (:meth:`models`),
    and document parsing (:meth:`parse_page`). Request calls are thread-safe
    up to the stated concurrency cap. Do not call :meth:`close` while
    requests are in flight. The client does no caching, and retries are
    limited to timeout, network, and retryable protocol failures plus
    retryable HTTP statuses.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 180.0,
        max_retries: int = 5,
        concurrency: int = 4,
        transport: httpx.BaseTransport | None = None,
        on_event: Callable[[str], None] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        """Create a client.

        ``timeout`` is in seconds per request attempt. ``max_retries`` is the
        number of retries after the first attempt, so 0 means one attempt.
        ``concurrency`` caps simultaneous in-flight requests. ``transport``
        injects an ``httpx`` transport, mainly for tests. ``on_event``
        receives truncated retry messages and defaults to a no-op.
        ``sleep`` injects the retry delay function and defaults to
        ``time.sleep``. The base URL host is validated before the
        Authorization header is installed. Invalid values raise
        :class:`NimError` instead of failing later inside a request.
        """
        if not isinstance(api_key, str) or not api_key.strip():
            raise NimError("NVIDIA_API_KEY is not set")
        if not isinstance(base_url, str) or not base_url.strip():
            raise NimError("base_url is not set")
        parsed = urlparse(base_url.strip())
        host = (parsed.hostname or "").lower()
        if not host:
            raise NimError(f"base_url has no host: {_shorten(base_url)}")
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and host in _LOCAL_HOSTS
        ):
            raise NimError("base_url must use https (http is allowed for localhost)")
        if max_retries < 0:
            raise NimError("max_retries must be >= 0")
        if concurrency < 1:
            raise NimError("concurrency must be >= 1")
        if not math.isfinite(timeout) or timeout <= 0:
            raise NimError("timeout must be > 0")
        self._base_url = base_url.strip().rstrip("/")
        self._base_host = host
        self._on_event = on_event if on_event is not None else (lambda _msg: None)
        self._sleep_fn: Callable[[float], None] = (
            sleep if sleep is not None else (lambda seconds: time.sleep(seconds))
        )
        self._client = httpx.Client(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )
        self._max_retries = max_retries
        self._slots = threading.BoundedSemaphore(concurrency)

    def _emit(self, message_text: str) -> None:
        with suppress(Exception):
            self._on_event(message_text[:500])

    def close(self) -> None:
        """Close the underlying client. Do not call during in-flight requests."""
        self._client.close()

    def __enter__(self) -> NimClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def models(self) -> list[str]:
        """Return the sorted model ids the account can call.

        Raises :class:`NimError` when the response is not a JSON object with
        a ``data`` list of objects carrying ``id``. There is no fallback.
        """
        response = self._request("GET", "/models")
        data = _response_json(response)
        if not isinstance(data, dict):
            raise NimError(f"unexpected models response: {_shorten(data)}")
        entries = data.get("data", [])
        if not isinstance(entries, list):
            raise NimError(f"unexpected models response: {_shorten(data)}")
        try:
            return sorted(str(entry["id"]) for entry in entries)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise NimError(f"unexpected models response: {_shorten(data)}") from exc

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> str:
        """Run one chat completion and return the reply text.

        Raises :class:`NimError` on a truncated completion, a non-object
        response, or a missing or non-string content value. There is no
        fallback text.
        """
        return self.chat_reply(
            model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
        ).content

    def chat_reply(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ChatReply:
        """Run one chat completion and keep the model and usage it reports.

        The error conditions match :meth:`chat`. ``model`` comes from the
        response, not from the request, and ``usage`` is the raw token
        accounting object when the API includes one.
        """
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        response = self._request("POST", "/chat/completions", json=payload)
        data = _response_json(response)
        if not isinstance(data, dict):
            raise NimError(f"unexpected response shape: {_shorten(data)}")
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (AttributeError, KeyError, IndexError, TypeError) as exc:
            raise NimError(f"unexpected response shape: {_shorten(data)}") from exc
        if isinstance(choice, dict) and choice.get("finish_reason") == "length":
            raise NimError(
                f"chat completion truncated (finish_reason=length): {_shorten(data)}"
            )
        if not isinstance(content, str):
            raise NimError(f"unexpected response shape: {_shorten(data)}")
        reported_model = data.get("model")
        usage = data.get("usage")
        return ChatReply(
            content=content,
            model=reported_model if isinstance(reported_model, str) else None,
            usage=usage if isinstance(usage, dict) else None,
        )

    def parse_page(
        self,
        image: Path,
        *,
        parse_url: str = "",
        max_output_tokens: int = 8192,
    ) -> str:
        """Call the document parse endpoint, which takes multipart form data.

        A relative ``parse_url`` resolves against ``base_url``. An empty
        ``parse_url`` uses the NVIDIA parse endpoint only when ``base_url``
        is on an NVIDIA host, and otherwise raises :class:`NimError` asking
        for an explicit URL. A ``parse_url`` on a host other than the base
        host or an NVIDIA parse host is refused before any request, so the
        Authorization header is never sent to it. Raises :class:`NimError`
        on an unsupported image suffix or a malformed response.
        """
        url = self._resolve_parse_url(parse_url)
        options = {"decoding": {"max_output_tokens": max_output_tokens}}
        response = self._request(
            "POST",
            url,
            headers={"Accept": "application/json"},
            files={
                "document": (image.name, image.read_bytes(), _mime(image)),
                "options": (None, json.dumps(options), "application/json"),
            },
        )
        data = _response_json(response)
        if not isinstance(data, dict):
            raise NimError(f"unexpected parse response: {_shorten(data)}")
        try:
            content = data["content"]
        except (KeyError, TypeError) as exc:
            raise NimError(f"unexpected parse response: {_shorten(data)}") from exc
        if not isinstance(content, str):
            raise NimError(f"unexpected parse response: {_shorten(data)}")
        return content

    def _resolve_parse_url(self, parse_url: str) -> str:
        if not isinstance(parse_url, str):
            raise NimError("parse_url must be a string")
        given = parse_url.strip()
        if not given:
            if self._base_host in _PARSE_HOSTS:
                return DEFAULT_PARSE_URL
            raise NimError(
                "parse_url is required when base_url is not on an NVIDIA host"
            )
        if urlparse(given).scheme:
            resolved = given
        else:
            resolved = urljoin(self._base_url + "/", given)
        host = (urlparse(resolved).hostname or "").lower()
        if not host:
            raise NimError(f"parse_url has no host: {_shorten(given)}")
        if host != self._base_host and host not in _PARSE_HOSTS:
            raise NimError(
                f"parse_url host '{host}' is not the base host "
                f"'{self._base_host}' or an NVIDIA parse host. "
                "Refused before sending Authorization."
            )
        return resolved

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        # The slot is held only around the actual request. Retry sleeps run
        # outside the slot so a backing-off worker cannot starve the others.
        # Only timeout, network, and retryable protocol failures retry.
        # Invalid URLs and other permanent protocol errors fail at once.
        for attempt in range(self._max_retries + 1):
            try:
                with self._slots:
                    response = self._client.request(method, path, **kwargs)
            except (httpx.InvalidURL, httpx.UnsupportedProtocol) as exc:
                raise NimError(f"{method} {path} failed: {_shorten(str(exc))}") from exc
            except _RETRYABLE_EXCEPTIONS as exc:
                if attempt == self._max_retries:
                    raise NimError(
                        f"{method} {path} failed: {_shorten(str(exc))}"
                    ) from exc
                self._emit(
                    f"retrying {method} {path} after attempt {attempt + 1}: "
                    f"{_shorten(str(exc))}"
                )
                self._sleep(attempt, None)
                continue
            except httpx.HTTPError as exc:
                raise NimError(f"{method} {path} failed: {_shorten(str(exc))}") from exc
            if response.status_code in RETRY_STATUS and attempt < self._max_retries:
                self._emit(
                    f"retrying {method} {path} after status {response.status_code}"
                )
                self._sleep(attempt, response.headers.get("retry-after"))
                continue
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                detail = response.text[:500]
                raise NimError(
                    f"{method} {path} returned {response.status_code}: {detail}"
                ) from exc
            return response
        raise AssertionError("unreachable")

    def _sleep(self, attempt: int, retry_after: str | None) -> None:
        self._sleep_fn(self._retry_delay(attempt, retry_after))

    @staticmethod
    def _retry_delay(attempt: int, retry_after: str | None) -> float:
        """Return the delay in seconds for one retry.

        A numeric ``Retry-After`` is clamped to 60 seconds. Negative and
        NaN values fall back to exponential backoff. An HTTP-date value is
        converted to a clamped delay from now. Anything else backs off.
        """
        backoff = min(2**attempt + random.random(), 30.0)
        if not retry_after:
            return backoff
        try:
            value = float(retry_after)
        except ValueError:
            try:
                when = parsedate_to_datetime(retry_after)
            except (TypeError, ValueError):
                return backoff
            if when is None:
                return backoff
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            delay = when.timestamp() - datetime.now(UTC).timestamp()
            if not math.isfinite(delay) or delay < 0:
                return backoff
            return min(delay, 60.0)
        if math.isnan(value) or value < 0:
            return backoff
        if math.isinf(value):
            return 60.0
        return min(value, 60.0)
