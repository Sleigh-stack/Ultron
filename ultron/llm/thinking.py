"""Reasoning-trace filtering.

Some local models emit ``<thinking>`` (or ``<think>`` / ``<reasoning>``) blocks
before the answer. Those blocks must never reach the speaker, and they must be
removed while streaming — buffering the whole reply first would defeat the point
of streaming.

:class:`ThinkingFilter` is a small deterministic state machine over tokens, so
it can be tested without a model.
"""

from __future__ import annotations

import re

__all__ = ["HIDDEN_TAGS", "strip_thinking", "ThinkingFilter"]

HIDDEN_TAGS = frozenset({"think", "thinking", "reasoning"})

_COMPLETE_PATTERN = re.compile(
    r"<\s*(think|thinking|reasoning)\s*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_PATTERN = re.compile(
    r"<\s*(think|thinking|reasoning)\s*>.*",
    re.IGNORECASE | re.DOTALL,
)


def strip_thinking(text: str) -> str:
    """Remove complete and unterminated reasoning blocks from ``text``."""
    cleaned = _COMPLETE_PATTERN.sub("", text)
    cleaned = _UNCLOSED_PATTERN.sub("", cleaned)
    return cleaned.strip()


class ThinkingFilter:
    """Incremental filter that hides reasoning blocks while streaming.

    ``feed()`` returns whatever text is safe to display right now. ``flush()``
    returns the remainder once the stream ends.
    """

    def __init__(self, max_tag_length: int = 32) -> None:
        self._buffer = ""
        self._hidden_tag: str | None = None
        self._max_tag_length = max_tag_length

    @property
    def inside_hidden_block(self) -> bool:
        return self._hidden_tag is not None

    def feed(self, token: str) -> str:
        if not token:
            return ""
        self._buffer += token
        visible: list[str] = []

        while True:
            if self._hidden_tag is not None:
                closing = f"</{self._hidden_tag}>"
                index = self._buffer.lower().find(closing)
                if index == -1:
                    # Nothing is displayable while a hidden block is open. Keep
                    # only enough of the tail to recognise a closing tag that
                    # arrives split across tokens; drop the rest so the buffer
                    # cannot grow without bound.
                    keep = len(closing) - 1
                    self._buffer = self._buffer[-keep:] if keep > 0 else ""
                    break
                self._buffer = self._buffer[index + len(closing):]
                self._hidden_tag = None
                continue

            lt = self._buffer.find("<")
            if lt == -1:
                visible.append(self._buffer)
                self._buffer = ""
                break

            if lt > 0:
                visible.append(self._buffer[:lt])
                self._buffer = self._buffer[lt:]

            gt = self._buffer.find(">")
            if gt == -1:
                if len(self._buffer) > self._max_tag_length:
                    # Not a tag after all — a stray comparison operator.
                    visible.append(self._buffer)
                    self._buffer = ""
                break

            name = self._buffer[1:gt].strip().lower()
            if name in HIDDEN_TAGS:
                self._hidden_tag = name
                self._buffer = self._buffer[gt + 1:]
                continue

            visible.append(self._buffer[:gt + 1])
            self._buffer = self._buffer[gt + 1:]

        return "".join(visible)

    def flush(self) -> str:
        """Return remaining visible text, discarding any open hidden block."""
        remaining = "" if self._hidden_tag is not None else self._buffer
        self._buffer = ""
        self._hidden_tag = None
        return remaining

    def reset(self) -> None:
        self._buffer = ""
        self._hidden_tag = None
