"""Voice entry point: ``python -m ultron``."""

from __future__ import annotations

import sys
from typing import Optional, Sequence

from .assistant import build_assistant
from .errors import ConfigError, UltronError
from .logging_setup import get_logger

logger = get_logger(__name__)


def main(argv: Optional[Sequence[str]] = None) -> int:
    del argv  # no command-line flags yet; configuration comes from ULTRON_*
    try:
        assistant = build_assistant()
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except UltronError as exc:
        print(f"startup failed: {exc}", file=sys.stderr)
        return 1

    try:
        assistant.run()
    except UltronError as exc:
        logger.error("fatal: %s", exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
