"""What every engine has in common. An engine turns one photo into a raw caption."""

from __future__ import annotations

import re
from typing import Any, Protocol

from PIL import Image

PROMPT = (
    "Describe this image for use as a filename. "
    "Return exactly one concise lowercase phrase with 4 to 10 words. "
    "Focus only on the main visible subject or scene. "
    "Include text only if it is central and clearly readable. "
    "Do not mention camera terms, artistic commentary, or uncertainty. "
    "Do not say 'image', 'photo', 'picture', 'screenshot', 'showing', or 'featuring' "
    "unless absolutely necessary. "
    "Do not include dimensions, dates, file extensions, quotes, emojis, or sentence punctuation."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class EngineError(Exception):
    """The engine can't go on, so the run has to stop."""


class PhotoError(Exception):
    """One photo couldn't be captioned. The others still can."""


class Engine(Protocol):
    settings: dict[str, object]
    """Everything that shapes a caption. A caption is reused only while this stays the same."""

    at_once: int
    """How many photos it captions at the same time."""

    def prepare(self, image: Image.Image) -> Any:
        """The slow work before the model, done ahead of time. The image is upright RGB."""

    def caption(self, prepared: Any) -> str:
        """The caption as the model gave it. Raises PhotoError or EngineError."""

    def stop(self) -> None:
        """Give up on the captions that are under way, because the user asked to stop."""

    def close(self) -> None: ...


def strip_thinking_tokens(text: str) -> str:
    """Remove <think>...</think> reasoning blocks from what a model said."""
    return _THINK_RE.sub("", text).strip()
