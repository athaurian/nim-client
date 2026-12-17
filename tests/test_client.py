"""Tests for the shared NIM client."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from nimclient import (
    NimClient,
    NimError,
    image_part,
    parse_json_reply,
    parse_json_reply_detailed,
)

Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler, *, max_retries: int = 5) -> NimClient:
    return NimClient(
        "https://example.test/v1",
        "test-key",
        max_retries=max_retries,
        transport=httpx.MockTransport(handler),
    )


def test_chat_retries_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nimclient.client.time.sleep", lambda *_: None)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    client = _client(handler)
    assert client.chat("m", [{"role": "user", "content": "hello"}]) == "hi"
    assert len(calls) == 2


def test_chat_reply_keeps_model_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "vendor/model-1",
                "choices": [{"message": {"content": "hi"}}],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                    "total_tokens": 4,
                },
            },
        )

    client = _client(handler)
    reply = client.chat_reply("m", [{"role": "user", "content": "hello"}])
    assert reply.content == "hi"
    assert reply.model == "vendor/model-1"
    assert reply.usage == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


def test_chat_reply_leaves_missing_fields_none() -> None:
    client = _client(
        lambda request: httpx.Response(
            200, json={"choices": [{"message": {"content": "hi"}}]}
        )
    )
    reply = client.chat_reply("m", [{"role": "user", "content": "hello"}])
    assert reply.content == "hi"
    assert reply.model is None
    assert reply.usage is None


def test_chat_raises_after_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nimclient.client.time.sleep", lambda *_: None)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client = _client(handler, max_retries=2)
    with pytest.raises(NimError):
        client.chat("m", [{"role": "user", "content": "hello"}])


def test_models_lists_ids() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200, json={"data": [{"id": "b/model"}, {"id": "a/model"}]}
        )

    client = _client(handler)
    assert client.models() == ["a/model", "b/model"]


def test_missing_api_key_raises() -> None:
    with pytest.raises(NimError):
        NimClient("https://example.test/v1", "")


def test_chat_rejects_unexpected_shape() -> None:
    client = _client(lambda request: httpx.Response(200, json={"nope": True}))
    with pytest.raises(NimError):
        client.chat("m", [{"role": "user", "content": "hello"}])


def test_parse_page_rejects_unexpected_shape(tmp_path: Path) -> None:
    png = tmp_path / "page.png"
    png.write_bytes(b"\x89PNG fake")
    client = _client(lambda request: httpx.Response(200, json={"nope": True}))
    with pytest.raises(NimError):
        client.parse_page(png)


def test_client_closes() -> None:
    client = _client(lambda request: httpx.Response(200, json={}))
    client.close()
    assert client._client.is_closed


def test_parse_page_posts_multipart(tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["content_type"] = request.headers["content-type"]
        seen["body"] = request.content
        return httpx.Response(200, json={"content": "parsed"})

    png = tmp_path / "page.png"
    png.write_bytes(b"\x89PNG fake")
    client = NimClient(
        "https://ai.api.nvidia.com/v1",
        "test-key",
        transport=httpx.MockTransport(handler),
    )
    assert client.parse_page(png) == "parsed"
    assert str(seen["url"]).startswith(
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"
    )
    assert str(seen["content_type"]).startswith("multipart/form-data")
    body = seen["body"]
    assert isinstance(body, bytes)
    assert b'name="document"' in body
    assert b'name="options"' in body


def test_parse_page_uses_given_url(tmp_path: Path) -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"content": "parsed"})

    png = tmp_path / "page.png"
    png.write_bytes(b"\x89PNG fake")
    _client(handler).parse_page(png, parse_url="https://example.test/parse")
    assert seen["url"] == "https://example.test/parse"


def test_image_part_encodes_png(tmp_path: Path) -> None:
    png = tmp_path / "x.png"
    png.write_bytes(b"\x89PNG fake")
    part = image_part(png)
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/png;base64,")


def test_parse_json_reply_handles_fences() -> None:
    assert parse_json_reply('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_reply("Here: [1, 2] done") == [1, 2]


def test_parse_json_reply_repairs_unquoted_values() -> None:
    reply = '{"score": 5, "grounded": true, "reason": The page says so.}'
    assert parse_json_reply(reply) == {
        "score": 5,
        "grounded": True,
        "reason": "The page says so.",
    }


def test_parse_json_reply_rejects_prose() -> None:
    with pytest.raises(NimError):
        parse_json_reply("no json here")


def test_parse_json_reply_detailed_flags_clean_and_repaired() -> None:
    clean = parse_json_reply_detailed('{"a": 1}')
    assert clean.value == {"a": 1}
    assert clean.repaired is False
    seen: list[str] = []
    repaired = parse_json_reply_detailed(
        '{"reason": The page says so.}',
        on_repair=seen.append,
    )
    assert repaired.value == {"reason": "The page says so."}
    assert repaired.repaired is True
    assert repaired.source == "repair"
    assert len(seen) == 1


def test_parse_json_reply_prefers_json_fence() -> None:
    text = '```text\n{"a": 999}\n```\n```json\n{"a": 1}\n```'
    assert parse_json_reply(text) == {"a": 1}


def test_parse_json_reply_rejects_scalar_and_non_string() -> None:
    with pytest.raises(NimError):
        parse_json_reply("5")
    with pytest.raises(NimError):
        parse_json_reply(5)  # type: ignore[arg-type]


def test_image_part_rejects_unsupported_suffix(tmp_path: Path) -> None:
    gif = tmp_path / "x.gif"
    gif.write_bytes(b"GIF89a fake")
    with pytest.raises(NimError):
        image_part(gif)
    jpg = tmp_path / "x.jpg"
    jpg.write_bytes(b"\xff\xd8 fake")
    assert image_part(jpg)["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_parse_page_relative_url_resolves_against_base(tmp_path: Path) -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"content": "parsed"})

    png = tmp_path / "page.png"
    png.write_bytes(b"\x89PNG fake")
    _client(handler).parse_page(png, parse_url="parse")
    assert seen["url"] == "https://example.test/v1/parse"


def test_parse_page_requires_url_for_non_nvidia_base(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"content": "parsed"})

    png = tmp_path / "page.png"
    png.write_bytes(b"\x89PNG fake")
    with pytest.raises(NimError, match="parse_url is required"):
        _client(handler).parse_page(png)
    assert calls == []


def test_parse_page_refuses_cross_host_before_request(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"content": "parsed"})

    png = tmp_path / "page.png"
    png.write_bytes(b"\x89PNG fake")
    with pytest.raises(NimError, match="Refused before sending Authorization"):
        _client(handler).parse_page(png, parse_url="https://evil.test/parse")
    assert calls == []


def test_permanent_protocol_error_does_not_retry() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.UnsupportedProtocol("unsupported scheme")

    client = _client(handler, max_retries=3)
    with pytest.raises(NimError):
        client.chat("m", [{"role": "user", "content": "hello"}])
    assert len(calls) == 1


def test_network_error_retries_and_reports_event() -> None:
    calls: list[httpx.Request] = []
    events: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("slow")
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    client = NimClient(
        "https://example.test/v1",
        "test-key",
        max_retries=2,
        transport=httpx.MockTransport(handler),
        on_event=events.append,
        sleep=lambda _seconds: None,
    )
    assert client.chat("m", [{"role": "user", "content": "hello"}]) == "hi"
    assert len(calls) == 2
    assert events and "retrying" in events[0]


def test_retry_after_delay_guards() -> None:
    assert NimClient._retry_delay(0, "inf") == 60.0
    assert NimClient._retry_delay(0, "120") == 60.0
    assert NimClient._retry_delay(0, "2") == 2.0
    negative = NimClient._retry_delay(0, "-5")
    assert 1.0 <= negative < 2.0
    nan_delay = NimClient._retry_delay(0, "nan")
    assert 1.0 <= nan_delay < 2.0
    from email.utils import formatdate

    when = formatdate(int(__import__("time").time()) + 5, usegmt=True)
    http_date_delay = NimClient._retry_delay(0, when)
    assert 0.0 < http_date_delay <= 5.0


def test_error_message_truncates_large_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nimclient.client.time.sleep", lambda *_: None)
    client = _client(
        lambda request: httpx.Response(500, text="x" * 5000),
        max_retries=0,
    )
    with pytest.raises(NimError) as excinfo:
        client.chat("m", [{"role": "user", "content": "hello"}])
    assert len(str(excinfo.value)) < 700


def test_models_rejects_non_object_response() -> None:
    client = _client(lambda request: httpx.Response(200, json=[1, 2]))
    with pytest.raises(NimError):
        client.models()
