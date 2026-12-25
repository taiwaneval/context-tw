"""Deterministic sentence segmentation for Jev / Decider V1.3 evidence indexing.

Jev outputs categorical choices only (max 255 options) and does not emit
free-form strings. Pre-splitting model outputs into numbered sentences S0..Sn
lets both judges point to exact verbatim spans without hallucinated quotes.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_URL_RE = re.compile(r"https?://\S+")
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_CJK_TERMINATORS = "。！？"
_ASCII_TERMINATORS = ".!?"
_CLOSING_BRACKETS = frozenset("」』）)】》\"'")


@dataclass(frozen=True, slots=True)
class NumberedSentence:
    """One deterministic sentence span indexed from 0."""

    index: int
    text: str


def split_sentences(text: str, *, max_sentences: int = 250) -> list[NumberedSentence]:
    """Split CJK/English text into numbered sentences capped at ``max_sentences``."""
    if max_sentences < 1:
        raise ValueError("max_sentences must be >= 1")
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    raw_segments: list[str] = []
    for line in cleaned.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        raw_segments.extend(_split_line(stripped))

    if len(raw_segments) > max_sentences:
        merged_tail = " ".join(raw_segments[max_sentences - 1 :])
        raw_segments = [*raw_segments[: max_sentences - 1], merged_tail]

    return [NumberedSentence(index=idx, text=seg) for idx, seg in enumerate(raw_segments)]


def format_numbered_sentences(sentences: Sequence[NumberedSentence]) -> str:
    """Render numbered sentences for judge prompts and the adjudication workbench."""
    if not sentences:
        return "(空回覆)"
    return "\n".join(f"[S{sentence.index}] {sentence.text}" for sentence in sentences)


def _split_line(line: str) -> list[str]:
    protected_spans = [m.span() for m in _URL_RE.finditer(line)]
    decimal_positions = {m.start() for m in _DECIMAL_RE.finditer(line)}

    def _is_protected(pos: int) -> bool:
        if pos in decimal_positions:
            return True
        return any(start <= pos < end for start, end in protected_spans)

    segments: list[str] = []
    start = 0
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        is_cjk_end = ch in _CJK_TERMINATORS
        is_ascii_end = (
            ch in _ASCII_TERMINATORS
            and not _is_protected(i)
            and (i + 1 == n or line[i + 1].isspace() or line[i + 1] in _CLOSING_BRACKETS)
        )
        if is_cjk_end or is_ascii_end:
            end = i + 1
            while end < n and line[end] in _CLOSING_BRACKETS:
                end += 1
            chunk = line[start:end].strip()
            if chunk:
                segments.append(chunk)
            start = end
            i = end
            continue
        i += 1

    tail = line[start:].strip()
    if tail:
        segments.append(tail)
    return segments
