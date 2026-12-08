"""Text-only conversation: ``python -m ultron.text``.

Useful for checking the model, the prompt and the tool context without touching
the microphone or the speech engine.
"""

from __future__ import annotations

import sys
from typing import Optional, Sequence, TextIO

from .config import UltronConfig
from .errors import ConfigError, ModelError
from .llm.brain import UltronBrain
from .logging_setup import configure_logging, get_logger
from .tools.realtime import RealtimeTools

logger = get_logger(__name__)

EXIT_COMMANDS = {"exit", "quit", "/bye"}


def run_repl(
    brain: UltronBrain,
    tools: RealtimeTools,
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> None:
    """Read, answer, repeat. Returns on EOF or an exit command."""
    print("ULTRON ONLINE — type exit, quit or /bye to leave.", file=stdout)
    while True:
        try:
            line = input("You: ") if stdin is sys.stdin else stdin.readline()
        except (EOFError, KeyboardInterrupt):
            print("\nULTRON OFFLINE", file=stdout)
            return

        if not line:
            print("\nULTRON OFFLINE", file=stdout)
            return

        text = line.strip()
        if not text:
            continue
        if text.lower() in EXIT_COMMANDS:
            print("ULTRON OFFLINE", file=stdout)
            return

        context = None
        try:
            intent = tools.detect(text)
            context = tools.context_for(intent) if intent else None
        except Exception as exc:  # tool failures must not end the session
            logger.warning("tool lookup failed: %s", exc)

        try:
            reply = brain.ask(text, tool_context=context)
        except ModelError as exc:
            print(f"ULTRON: [model unavailable: {exc}]", file=stdout)
            continue
        print(f"ULTRON: {reply}", file=stdout)


def main(argv: Optional[Sequence[str]] = None) -> int:
    del argv
    try:
        config = UltronConfig.from_env()
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    configure_logging(config.log_level)
    run_repl(UltronBrain(config.llm), RealtimeTools(config.location))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
