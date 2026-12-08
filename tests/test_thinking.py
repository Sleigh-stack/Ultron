"""Reasoning traces must never reach the speaker, including across token splits."""

from __future__ import annotations

import pytest

from ultron.llm.thinking import ThinkingFilter, strip_thinking


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello there", "Hello there"),
        ("<thinking>secret</thinking>Visible", "Visible"),
        ("A<THINKING>secret</THINKING>B", "AB"),
        ("<reasoning>why</reasoning>Answer", "Answer"),
        ("<thinking>never closed", ""),
        ("Answer<thinking>trailing", "Answer"),
        ("", ""),
        ("< thinking >spaced</ thinking >done", "done"),
    ],
)
def test_strip_thinking(text, expected):
    assert strip_thinking(text) == expected


def test_filter_streams_visible_text_around_a_block():
    filter_ = ThinkingFilter()
    assert filter_.feed("Sure") == "Sure"
    assert filter_.feed("<thinking>") == ""
    assert filter_.feed("hidden words") == ""
    assert filter_.feed("</thinking>") == ""
    assert filter_.feed(" — done.") == " — done."
    assert filter_.flush() == ""


def test_filter_survives_tags_split_across_tokens():
    filter_ = ThinkingFilter()
    visible = "".join(filter_.feed(part) for part in ["<th", "ink", "ing>", "sec", "ret", "</thi", "nking>", "Hi"])
    visible += filter_.flush()
    assert visible == "Hi"


def test_filter_hides_an_unterminated_block_entirely():
    filter_ = ThinkingFilter()
    emitted = filter_.feed("<thinking>I should not say this")
    emitted += filter_.flush()
    assert emitted == ""


def test_filter_passes_through_stray_angle_brackets():
    filter_ = ThinkingFilter(max_tag_length=8)
    emitted = filter_.feed("a < b and 3 > 2")
    emitted += filter_.flush()
    assert "a < b and 3 > 2" == emitted


def test_filter_exposes_hidden_state():
    filter_ = ThinkingFilter()
    filter_.feed("<thinking>")
    assert filter_.inside_hidden_block is True
    filter_.feed("</thinking>")
    assert filter_.inside_hidden_block is False


def test_reset_clears_partial_state():
    filter_ = ThinkingFilter()
    filter_.feed("<thinking>partial")
    filter_.reset()
    assert filter_.flush() == ""
    assert filter_.inside_hidden_block is False
