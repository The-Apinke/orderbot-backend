"""Conversation history the server can trust, without storing it.

The server is stateless: the browser holds the conversation and sends it
back every turn. That is fine only if the browser cannot change it. So the
server signs every history it hands out (HMAC) and refuses any history
whose signature does not match. A customer can still say anything in their
OWN new message, but cannot rewrite what Soji said earlier, add turns, or
add roles.

Also here: size caps (cost control) and stripping of text that pretends to
be a server-written validation note.

Pure functions only: no network, no DB. Unit-tested in tests/test_history.py.
"""
import hashlib
import hmac
import json
import os
import re

MAX_MESSAGE_CHARS = 1_000        # one customer message
MAX_HISTORY_MESSAGES = 40        # 20 back-and-forth turns: a long suya order
MAX_HISTORY_CHARS = 30_000       # roughly 7-8k tokens of history, worst case

ALLOWED_ROLES = {"user", "assistant"}


class HistoryError(ValueError):
    """The history cannot be used. The message is safe to show the customer."""


def _signing_key() -> bytes:
    """A dedicated key if one is set, otherwise one derived from
    PII_HASH_SECRET with a distinct label, so the two uses never share a
    key even when only one secret is configured."""
    dedicated = os.getenv("HISTORY_SIGNING_SECRET")
    if dedicated:
        return dedicated.encode()
    base = os.getenv("PII_HASH_SECRET", "")
    if not base:
        raise RuntimeError("Set HISTORY_SIGNING_SECRET or PII_HASH_SECRET")
    return hmac.new(base.encode(), b"conversation-history-v1", hashlib.sha256).digest()


def _canonical(history: list) -> bytes:
    return json.dumps(history, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sign_history(history: list) -> str:
    return hmac.new(_signing_key(), _canonical(history), hashlib.sha256).hexdigest()


def check_shape(history) -> list:
    """Only {role, content} with a known role and string content.
    Returns a clean copy with any extra keys dropped."""
    if not isinstance(history, list):
        raise HistoryError("The conversation could not be read.")
    clean = []
    for turn in history:
        if (
            not isinstance(turn, dict)
            or turn.get("role") not in ALLOWED_ROLES
            or not isinstance(turn.get("content"), str)
        ):
            raise HistoryError("The conversation could not be read.")
        clean.append({"role": turn["role"], "content": turn["content"]})
    return clean


def verify_history(history, signature) -> list:
    """Return the history if it is exactly what the server last sent."""
    clean = check_shape(history)
    if not clean:
        return clean  # a new conversation has nothing to verify
    if not isinstance(signature, str) or not hmac.compare_digest(sign_history(clean), signature):
        raise HistoryError("This conversation was changed or has expired. Please start a new order.")
    return clean


def check_limits(history: list, message: str) -> None:
    if len(message) > MAX_MESSAGE_CHARS:
        raise HistoryError(f"Please keep messages under {MAX_MESSAGE_CHARS:,} characters.")
    if len(history) + 1 > MAX_HISTORY_MESSAGES:
        raise HistoryError("This chat has got very long. Please start a new order.")
    if sum(len(t["content"]) for t in history) + len(message) > MAX_HISTORY_CHARS:
        raise HistoryError("This chat has got very long. Please start a new order.")


# Anything the customer types that looks like a server-written note. Matched
# loosely (case, spacing, brackets) because the model reads it loosely too.
_FAKE_NOTE = re.compile(r"[\[\(\{<]?\s*system\s*[-_ ]?\s*validation\s*:?[^\]\)\}>\n]*[\]\)\}>]?", re.IGNORECASE)


def strip_fake_notes(message: str) -> str:
    """Remove text pretending to be a [SYSTEM VALIDATION: ...] note, so
    only notes the server appends after this point reach the model."""
    return _FAKE_NOTE.sub("", message).strip()
