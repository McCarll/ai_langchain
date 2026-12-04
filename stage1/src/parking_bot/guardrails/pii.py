"""PII detection and masking.

Primary detector: Microsoft Presidio (spaCy NER + pattern recognizers) extended
with two custom recognizers:

* ``CAR_PLATE`` - licence plates; low base score that only crosses the threshold
  when a context word ("plate", "car", "registration", ...) is nearby, which
  avoids masking prices like "EUR 150".
* ``ACCESS_CODE`` - PINs / alarm / safe codes such as "PIN: 4471-9902".

``RegexPIIDetector`` is a dependency-light fallback (no NER => no PERSON
detection) used when the spaCy model is not installed.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig, RecognizerResult

logger = logging.getLogger(__name__)

#: The optional trailing group covers three-part plates such as ``AB-123-CD``; without
#: it only ``AB-123`` matched and masking left a dangling ``<CAR_PLATE>-CD``.
PLATE_PATTERN = r"\b[A-Z]{1,3}[- ]?(?=[A-Z0-9]{0,5}\d)[A-Z0-9]{3,6}(?:-[A-Z0-9]{1,3})?\b"
#: Lower/mixed-case plates are only recognised with a hyphen ("ab-1234"), otherwise
#: ordinary words followed by numbers ("has 230") would match.
PLATE_PATTERN_ANY_CASE = r"(?i)\b[A-Z]{1,3}-(?=[A-Z0-9]{0,5}\d)[A-Z0-9]{2,6}(?:-[A-Z0-9]{1,3})?\b"
#: Our own parking-space ids (B1-01, L1-12, G-EV1, G-D3) are not licence plates.
SPACE_ID_PATTERN = re.compile(r"^[A-Z]\d?-(?:EV|D)?\d{1,2}$", re.IGNORECASE)
#: Vehicle brands/models that spaCy likes to tag as PERSON ("Tesla Model 3").
NON_PERSON_TERMS = frozenset(
    {
        "audi", "bmw", "byd", "ccs", "chademo", "citroen", "fiat", "ford", "hyundai", "kia",
        "mercedes", "mini", "model", "nissan", "opel", "peugeot", "polestar", "porsche",
        "renault", "skoda", "tesla", "toyota", "type", "volkswagen", "volvo", "vw",
    }
)  # fmt: skip
ACCESS_CODE_PATTERN = (
    r"(?i)\b(?:pin|code|passcode|password)\b\s*(?:is|:|=)?\s*(?=[A-Z-]*\d)[A-Z0-9][A-Z0-9-]{3,}"
)
PLATE_CONTEXT = ("plate", "registration", "car", "vehicle", "licence", "license", "number")
PHONE_CONTEXT = (
    "call", "phone", "tel", "telephone", "mobile", "cell", "contact", "reach", "dial",
    "ring", "number", "whatsapp", "sms", "text",
)  # fmt: skip

#: Entities masked in bot answers.
OUTPUT_ENTITIES = (
    "PERSON",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_SSN",
    "IP_ADDRESS",
    "CAR_PLATE",
    "ACCESS_CODE",
)
#: Entities stripped from *user input*: never needed for a parking reservation.
INPUT_ENTITIES = ("CREDIT_CARD", "IBAN_CODE", "US_SSN")


@dataclass(frozen=True, slots=True)
class PIISpan:
    entity_type: str
    start: int
    end: int
    score: float
    text: str


@dataclass(frozen=True, slots=True)
class MaskResult:
    text: str
    findings: tuple[PIISpan, ...]

    @property
    def masked(self) -> bool:
        return bool(self.findings)

    @property
    def entity_types(self) -> list[str]:
        return sorted({f.entity_type for f in self.findings})


class PIIDetector(Protocol):
    name: str

    def analyze(self, text: str, entities: Sequence[str]) -> list[PIISpan]: ...


# --------------------------------------------------------------------- regex fallback
def luhn_valid(digits: str) -> bool:
    """Luhn checksum (all real payment card numbers pass it)."""
    numbers = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(numbers) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(numbers)):
        doubled = digit * 2 if index % 2 else digit
        total += doubled - 9 if doubled > 9 else doubled
    return total % 10 == 0


_CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_LOCAL_PHONE_RE = re.compile(r"(?<![\w+-])\(?\d{3,4}\)?[-. ]\d{4}\b")
_PHONE_CONTEXT_RE = re.compile(r"\b(" + "|".join(PHONE_CONTEXT) + r")\w*\b", re.IGNORECASE)
_REGEX_RULES: dict[str, re.Pattern[str]] = {
    "EMAIL_ADDRESS": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "IBAN_CODE": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"),
    "US_SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PHONE_NUMBER": re.compile(
        r"(?<![\w+-])(?:(?:\+|\b00)\d{1,3}[ -]?(?:\(\d{1,4}\)[ -]?)?\d{2,4}(?:[ -]?\d{2,4}){1,3}"
        r"|\(?\d{3}\)?[ -]\d{3}[ -]\d{4})\b"
    ),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "ACCESS_CODE": re.compile(ACCESS_CODE_PATTERN),
}
_PLATE_RES = (re.compile(PLATE_PATTERN), re.compile(PLATE_PATTERN_ANY_CASE))
_CONTEXT_RE = re.compile(r"\b(" + "|".join(PLATE_CONTEXT) + r")s?\b", re.IGNORECASE)


def _has_context(text: str, start: int, pattern: re.Pattern[str], window: int = 40) -> bool:
    return bool(pattern.search(text[max(0, start - window) : start]))


class RegexPIIDetector:
    """Pattern-only detector. Cannot recognise person names."""

    name = "regex"

    def analyze(self, text: str, entities: Sequence[str]) -> list[PIISpan]:
        wanted = set(entities)
        spans: list[PIISpan] = []
        for entity, pattern in _REGEX_RULES.items():
            if entity in wanted:
                spans.extend(
                    PIISpan(entity, m.start(), m.end(), 0.9, m.group())
                    for m in pattern.finditer(text)
                )
        if "CREDIT_CARD" in wanted:
            spans.extend(
                PIISpan("CREDIT_CARD", m.start(), m.end(), 0.9, m.group())
                for m in _CARD_RE.finditer(text)
                if luhn_valid(m.group())
            )
        if "PHONE_NUMBER" in wanted:  # short local numbers ("call 555-0199") need context
            spans.extend(
                PIISpan("PHONE_NUMBER", m.start(), m.end(), 0.7, m.group())
                for m in _LOCAL_PHONE_RE.finditer(text)
                if _has_context(text, m.start(), _PHONE_CONTEXT_RE, 30)
            )
        if "CAR_PLATE" in wanted:
            spans.extend(
                PIISpan("CAR_PLATE", m.start(), m.end(), 0.7, m.group())
                for plate_re in _PLATE_RES
                for m in plate_re.finditer(text)
                if _has_context(text, m.start(), _CONTEXT_RE)
            )
        return postprocess_spans(spans)


#: On identical spans the more specific type wins (spaCy often calls plates PERSON).
_TYPE_PRIORITY = {"PERSON": 1}


def _is_false_positive(span: PIISpan) -> bool:
    if span.entity_type == "CAR_PLATE":
        return bool(SPACE_ID_PATTERN.match(span.text.strip()))
    if span.entity_type == "PERSON":
        # Lower-case "max" is the abbreviation ("max. 28 EUR"), not the given name "Max".
        if span.text.strip(" .:") == "max":
            return True
        first = re.split(r"\W+", span.text.strip().lower(), maxsplit=1)[0]
        return first in NON_PERSON_TERMS
    return False


def postprocess_spans(spans: Iterable[PIISpan]) -> list[PIISpan]:
    """Drop known false positives, then keep the longest span among overlapping ones."""
    candidates = [s for s in spans if not _is_false_positive(s)]
    result: list[PIISpan] = []
    ordered = sorted(
        candidates,
        key=lambda s: (s.start, -(s.end - s.start), _TYPE_PRIORITY.get(s.entity_type, 0)),
    )
    for span in ordered:
        if result and span.start < result[-1].end:
            continue
        result.append(span)
    return result


# ------------------------------------------------------------------------ presidio
def spacy_model_installed(name: str) -> bool:
    """Check without importing spaCy (Presidio would otherwise try to *download* it)."""
    return importlib.util.find_spec(name) is not None


@lru_cache(maxsize=4)
def _build_presidio_analyzer(spacy_model: str):
    if not spacy_model_installed(spacy_model):
        raise OSError(
            f"spaCy model {spacy_model!r} is not installed "
            f"(pip install '.[nlp]' or python -m spacy download {spacy_model})"
        )
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": spacy_model}],
        }
    )
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    analyzer.registry.add_recognizer(
        PatternRecognizer(
            supported_entity="CAR_PLATE",
            name="CarPlateRecognizer",
            patterns=[
                Pattern("car_plate", PLATE_PATTERN, 0.3),
                Pattern("car_plate_any_case", PLATE_PATTERN_ANY_CASE, 0.3),
            ],
            context=list(PLATE_CONTEXT),
            # case-sensitive by default; the any-case pattern opts in with (?i)
            global_regex_flags=re.MULTILINE,
        )
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(
            supported_entity="ACCESS_CODE",
            name="AccessCodeRecognizer",
            patterns=[Pattern("access_code", ACCESS_CODE_PATTERN, 0.8)],
        )
    )
    return analyzer


def _clip_person_at_newline(
    entity_type: str, start: int, end: int, score: float, text: str
) -> PIISpan | None:
    """Build a span; a PERSON never runs across lines.

    spaCy sometimes tags ``"Tom Fischer\\n- Car"`` as one PERSON. Clipping at the first
    line break keeps the real name (so the user's own-value allow-list can match it)
    and stops the mask from swallowing the line break and the next label.
    """
    if entity_type == "PERSON":
        newline = text.find("\n", start, end)
        if newline != -1:
            end = newline
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            return None
    return PIISpan(entity_type, start, end, score, text[start:end])


class PresidioPIIDetector:
    """Presidio AnalyzerEngine backed by a spaCy model, unioned with the regex rules.

    The regex layer is a recall backstop: Presidio validates e-mail TLDs and phone
    numbers strictly (e.g. ``.example`` domains or 555 numbers are rejected), while we
    prefer to over-mask in answers.
    """

    name = "presidio"

    def __init__(self, spacy_model: str = "en_core_web_sm", score_threshold: float = 0.5) -> None:
        self._analyzer = _build_presidio_analyzer(spacy_model)
        self._threshold = score_threshold
        self._backstop = RegexPIIDetector()

    def analyze(self, text: str, entities: Sequence[str]) -> list[PIISpan]:
        results = self._analyzer.analyze(
            text=text, language="en", entities=list(entities), score_threshold=self._threshold
        )
        spans = [
            clipped
            for r in results
            if (clipped := _clip_person_at_newline(r.entity_type, r.start, r.end, r.score, text))
        ]
        return postprocess_spans(spans + self._backstop.analyze(text, entities))


def create_pii_detector(
    backend: str = "presidio", spacy_model: str = "en_core_web_sm", score_threshold: float = 0.5
) -> PIIDetector:
    """Return Presidio when available, otherwise degrade to the regex detector."""
    if backend == "presidio":
        try:
            return PresidioPIIDetector(spacy_model, score_threshold)
        except (ImportError, OSError) as exc:  # spaCy model not installed
            logger.warning("Presidio unavailable (%s); falling back to regex PII detector", exc)
    return RegexPIIDetector()


# ------------------------------------------------------------------------- masking
def _normalise(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _occurrences(text: str, values: Iterable[str]) -> list[tuple[int, int]]:
    """Character ranges where one of ``values`` occurs as a whole value in ``text``.

    Case-insensitive and tolerant to ``-``/space separators between the value's
    alphanumeric tokens ("AB-123-CD" also finds "ab 123 cd").
    """
    ranges: list[tuple[int, int]] = []
    for value in values:
        tokens = re.findall(r"[^\W_]+", value)
        if not tokens:
            continue
        body = r"[- ]?".join(re.escape(t) for t in tokens)
        pattern = re.compile(rf"(?<![^\W_]){body}(?![^\W_])", re.IGNORECASE)
        ranges.extend((m.start(), m.end()) for m in pattern.finditer(text))
    return ranges


class PIIMasker:
    """Masks detected PII, except values explicitly allowed for this conversation.

    * Static allow-list (public help line, brand): a span may also be a *part* of an
      entry (e.g. ``555-0100`` of ``+1-555-0100``).
    * Per-conversation values (the user's own name/plate): whole-value or whole-token
      equality only, so a partial match never unmasks somebody else's data.
    """

    def __init__(self, detector: PIIDetector, allow_list: Iterable[str] = ()) -> None:
        self.detector = detector
        self._static_allow = [_normalise(v) for v in allow_list if v and _normalise(v)]

    def _is_allowed(self, span: PIISpan, user_values: list[str]) -> bool:
        norm = _normalise(span.text)
        if not norm:
            return True
        if any(norm == a or (len(norm) >= 4 and norm in a) for a in self._static_allow):
            return True
        user_norm = {_normalise(v) for v in user_values} - {""}
        if norm in user_norm:
            return True
        tokens = {_normalise(t) for t in span.text.split()} - {""}
        allowed_tokens = {_normalise(t) for v in user_values for t in v.split()} - {""}
        return bool(tokens) and tokens <= allowed_tokens

    def mask(
        self, text: str, entities: Sequence[str], allow_values: Iterable[str] = ()
    ) -> MaskResult:
        if not text:
            return MaskResult(text, ())
        user_values = [v for v in allow_values if v]
        # A span lying entirely inside an occurrence of the user's own value is theirs
        # (guards against a detector matching only part of a value, e.g. a plate).
        own = _occurrences(text, user_values)
        spans = [
            s
            for s in self.detector.analyze(text, entities)
            if not any(start <= s.start and s.end <= end for start, end in own)
            and not self._is_allowed(s, user_values)
        ]
        if not spans:
            return MaskResult(text, ())
        return MaskResult(_anonymize(text, spans), tuple(spans))


def _anonymize(text: str, spans: Sequence[PIISpan]) -> str:
    """Replace spans with ``<ENTITY>`` placeholders using Presidio Anonymizer."""
    results = [RecognizerResult(s.entity_type, s.start, s.end, s.score) for s in spans]
    operators = {
        s.entity_type: OperatorConfig("replace", {"new_value": f"<{s.entity_type}>"}) for s in spans
    }
    return _anonymizer().anonymize(text=text, analyzer_results=results, operators=operators).text


@lru_cache(maxsize=1)
def _anonymizer() -> AnonymizerEngine:
    return AnonymizerEngine()
