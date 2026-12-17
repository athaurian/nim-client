"""Shared NVIDIA NIM client used by calpdf and pdf-eval-harness."""

from nimclient.client import (
    DEFAULT_PARSE_URL,
    ChatReply,
    DocumentClient,
    NimClient,
    NimError,
    ParseOutcome,
    image_part,
    image_part_data,
    parse_json_reply,
    parse_json_reply_detailed,
    text_part,
)

__all__ = [
    "DEFAULT_PARSE_URL",
    "ChatReply",
    "DocumentClient",
    "NimClient",
    "NimError",
    "ParseOutcome",
    "image_part",
    "image_part_data",
    "parse_json_reply",
    "parse_json_reply_detailed",
    "text_part",
]
