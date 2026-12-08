"""Conversation with a local model through Ollama.

Design notes that matter:

* Tool context is injected into the request only, never into stored history, so
  a weather report from yesterday cannot leak into next week's conversation.
* Reasoning traces are filtered while streaming by :class:`ThinkingFilter`.
* Failure removes the dangling user turn, so a retry does not send the same
  message twice.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from ..config import LlmConfig
from ..errors import ModelError
from ..logging_setup import get_logger
from .prompts import FALLBACK_REPLY, TOOL_CONTEXT_TEMPLATE
from .thinking import ThinkingFilter, strip_thinking

logger = get_logger(__name__)

__all__ = ["UltronBrain"]

TokenCallback = Callable[[str], None]


class UltronBrain:
    """Streaming chat client with history and trace filtering."""

    def __init__(self, config: Optional[LlmConfig] = None, client=None) -> None:
        self.config = config or LlmConfig()
        self._client = client
        self.history: List[Dict[str, str]] = [
            {"role": "system", "content": self.config.system_prompt}
        ]

    # ----------------------------------------------------------------- client

    def _get_client(self):
        if self._client is None:
            try:
                import ollama  # local import: optional at import time
            except ImportError as exc:  # pragma: no cover - environment specific
                raise ModelError("the ollama package is not installed") from exc
            self._client = ollama.Client(host=self.config.ollama_host)
        return self._client

    # ------------------------------------------------------------- public API

    def build_messages(self, tool_context: Optional[str] = None) -> List[Dict[str, str]]:
        """Messages for the next request, including ephemeral tool context."""
        messages = list(self.history)
        if tool_context:
            messages.insert(
                len(messages) - 1,
                {"role": "system", "content": TOOL_CONTEXT_TEMPLATE.format(context=tool_context)},
            )
        return messages

    def ask(
        self,
        text: str,
        tool_context: Optional[str] = None,
        on_token: Optional[TokenCallback] = None,
    ) -> str:
        """Send one turn and return the cleaned reply.

        Raises :class:`ModelError` when the model cannot be reached; the caller
        decides how to recover.
        """
        if not text.strip():
            raise ModelError("cannot ask the model an empty question")

        self.history.append({"role": "user", "content": text})
        messages = self.build_messages(tool_context)
        stream_filter = ThinkingFilter()
        raw_parts: list[str] = []

        try:
            stream = self._get_client().chat(
                model=self.config.model,
                messages=messages,
                options={
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
                stream=True,
            )

            for chunk in stream:
                token = (chunk.get("message") or {}).get("content", "")
                if not token:
                    continue
                raw_parts.append(token)
                visible = stream_filter.feed(token)
                if visible and on_token is not None:
                    on_token(visible)

            tail = stream_filter.flush()
            if tail and on_token is not None:
                on_token(tail)

            reply = strip_thinking("".join(raw_parts)) or FALLBACK_REPLY
            self.history.append({"role": "assistant", "content": reply})
            logger.debug("reply: %s", reply)
            return reply

        except ModelError:
            self._drop_pending_user_turn()
            raise
        except Exception as exc:
            self._drop_pending_user_turn()
            raise ModelError(f"model request failed: {exc}") from exc

    def reset(self) -> None:
        """Clear conversation history, keeping the system prompt."""
        self.history = [{"role": "system", "content": self.config.system_prompt}]

    # ---------------------------------------------------------------- helpers

    def _drop_pending_user_turn(self) -> None:
        if len(self.history) > 1 and self.history[-1].get("role") == "user":
            self.history.pop()
