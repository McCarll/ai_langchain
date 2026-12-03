import string

import pytest

from parking_bot import prompts


def _placeholders(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (prompts.INTENT_SYSTEM, {"assistant", "in_progress"}),
        (prompts.INFO_SYSTEM, {"assistant", "now", "weekday", "context"}),
        (prompts.SMALLTALK_SYSTEM, {"assistant"}),
        (prompts.EXTRACTION_SYSTEM, {"now", "weekday", "timezone", "draft", "awaiting"}),
    ],
)
def test_prompt_placeholders(template, expected):
    assert _placeholders(template) == expected


def test_info_prompt_enforces_grounding_and_privacy():
    text = prompts.INFO_SYSTEM.lower()
    assert "only the context" in text
    assert "don't know" in text
    assert "never disclose" in text
