"""Guardrails facade used by the graph: input checks, input redaction, output masking."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.language_models import BaseChatModel

from parking_bot.config import Settings
from parking_bot.guardrails.injection import (
    InjectionVerdict,
    LLMInjectionClassifier,
    RuleBasedInjectionDetector,
)
from parking_bot.guardrails.pii import (
    INPUT_ENTITIES,
    OUTPUT_ENTITIES,
    MaskResult,
    PIIDetector,
    PIIMasker,
    create_pii_detector,
)

logger = logging.getLogger("parking_bot.guardrails")

REFUSAL_MESSAGE = (
    "Sorry, I can't help with that. I can only share public information about CityPark "
    "Central (opening hours, prices, availability, location, rules) and help you make "
    "your own reservation."
)


@dataclass(frozen=True, slots=True)
class GuardrailEvent:
    """Audit record. Contains entity *types* and rule names only, never raw values."""

    stage: Literal["input", "output"]
    action: Literal["blocked", "masked", "redacted"]
    detail: str

    def to_state(self) -> dict:
        return {"stage": self.stage, "action": self.action, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class InputCheck:
    allowed: bool
    text: str
    events: tuple[GuardrailEvent, ...] = field(default_factory=tuple)
    verdict: InjectionVerdict = field(default_factory=InjectionVerdict.safe)


@dataclass(frozen=True, slots=True)
class OutputCheck:
    text: str
    events: tuple[GuardrailEvent, ...] = field(default_factory=tuple)


class Guardrails:
    def __init__(
        self,
        pii_detector: PIIDetector,
        *,
        allow_list: Iterable[str] = (),
        llm_classifier: LLMInjectionClassifier | None = None,
    ) -> None:
        self.rules = RuleBasedInjectionDetector()
        self.llm_classifier = llm_classifier
        self.masker = PIIMasker(pii_detector, allow_list)

    @property
    def detector_name(self) -> str:
        return self.masker.detector.name

    def detect_injection(self, text: str) -> InjectionVerdict:
        verdict = self.rules.check(text)
        if not verdict.is_attack and self.llm_classifier is not None:
            verdict = self.llm_classifier.check(text)
        return verdict

    def redact_input(self, text: str) -> MaskResult:
        """Strip data we never need (card numbers, IBAN, SSN) before it is stored."""
        return self.masker.mask(text, INPUT_ENTITIES)

    def check_input(self, text: str) -> InputCheck:
        events: list[GuardrailEvent] = []
        redacted = self.redact_input(text)
        if redacted.masked:
            events.append(GuardrailEvent("input", "redacted", ",".join(redacted.entity_types)))
        verdict = self.detect_injection(redacted.text)
        if verdict.is_attack:
            events.append(GuardrailEvent("input", "blocked", f"{verdict.category}:{verdict.rule}"))
        for event in events:
            logger.warning("guardrail %s/%s: %s", event.stage, event.action, event.detail)
        return InputCheck(not verdict.is_attack, redacted.text, tuple(events), verdict)

    def check_output(self, text: str, allow_values: Iterable[str] = ()) -> OutputCheck:
        """Mask PII in an answer, except the current user's own details."""
        result = self.masker.mask(text, OUTPUT_ENTITIES, allow_values)
        if not result.masked:
            return OutputCheck(text)
        event = GuardrailEvent("output", "masked", ",".join(result.entity_types))
        logger.warning("guardrail %s/%s: %s", event.stage, event.action, event.detail)
        return OutputCheck(result.text, (event,))


def create_guardrails(settings: Settings, llm: BaseChatModel | None = None) -> Guardrails:
    detector = create_pii_detector(
        settings.guardrails_backend, settings.spacy_model, settings.pii_score_threshold
    )
    classifier = (
        LLMInjectionClassifier(llm) if settings.guardrails_llm_check and llm is not None else None
    )
    return Guardrails(detector, allow_list=settings.pii_allow_list, llm_classifier=classifier)
