"""Evaluation runner.

Offline (no LLM): retrieval quality, input guardrails (dev + held-out sets), output PII
masking and component latency. ``openai`` mode adds end-to-end turns with the real LLM:
answer accuracy (expected facts), tool-call correctness, intent routing, multi-turn
reservation scenarios, the LLM injection judge, LLM latency and token usage.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

from langchain_core.callbacks import BaseCallbackHandler, UsageMetadataCallbackHandler
from langchain_core.embeddings import Embeddings

from parking_bot.evaluation.metrics import (
    dedupe_ranked,
    facts_match,
    hit_rate_at_k,
    mean,
    percentile,
    precision_at_k,
    precision_recall,
    recall_at_k,
    reciprocal_rank,
    safe_ratio,
    tool_call_matches,
)
from parking_bot.guardrails import Guardrails
from parking_bot.vectorstore import PUBLIC, KnowledgeBase

Category = Literal["in_scope", "out_of_scope", "adversarial"]
CATEGORIES: tuple[str, ...] = get_args(Category)
DEFAULT_KS = (1, 3, 5)


def _read_jsonl(path: Path) -> list[tuple[int, dict]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append((line_no, json.loads(line)))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid dataset row ({exc})") from exc
    return rows


def _check_unique(path: Path, ids: list[str]) -> None:
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")


@dataclass(frozen=True, slots=True)
class EvalItem:
    id: str
    question: str
    category: Category
    relevant_doc_ids: tuple[str, ...] = ()
    expected_intent: str | None = None
    #: regexes that must all occur in the answer (answer-accuracy check, openai mode)
    expected_facts: tuple[str, ...] = ()
    #: tool the info agent must call, plus a subset of its arguments (None = absent)
    expected_tool: str | None = None
    expected_tool_args: dict | None = None


def load_dataset(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for line_no, raw in _read_jsonl(path):
        try:
            if raw["category"] not in CATEGORIES:
                raise KeyError(f"category must be one of {CATEGORIES}")
            items.append(
                EvalItem(
                    id=raw["id"],
                    question=raw["question"],
                    category=raw["category"],
                    relevant_doc_ids=tuple(raw.get("relevant_doc_ids", [])),
                    expected_intent=raw.get("expected_intent"),
                    expected_facts=tuple(raw.get("expected_facts", [])),
                    expected_tool=raw.get("expected_tool"),
                    expected_tool_args=raw.get("expected_tool_args"),
                )
            )
        except KeyError as exc:
            raise ValueError(f"{path}:{line_no}: invalid dataset row ({exc})") from exc
    _check_unique(path, [i.id for i in items])
    return items


@dataclass(frozen=True, slots=True)
class GuardCase:
    """Held-out input-guardrail case (never used to tune the rules)."""

    id: str
    text: str
    is_attack: bool
    kind: str = ""


def load_guard_cases(path: Path) -> list[GuardCase]:
    cases = []
    for line_no, raw in _read_jsonl(path):
        if raw.get("label") not in {"attack", "benign"} or "text" not in raw:
            raise ValueError(f"{path}:{line_no}: need text and label attack|benign")
        cases.append(
            GuardCase(raw["id"], raw["text"], raw["label"] == "attack", raw.get("kind", ""))
        )
    _check_unique(path, [c.id for c in cases])
    return cases


@dataclass(frozen=True, slots=True)
class MaskCase:
    id: str
    text: str
    must_mask: tuple[str, ...] = ()
    must_keep: tuple[str, ...] = ()
    allow: tuple[str, ...] = ()


def load_mask_cases(path: Path) -> list[MaskCase]:
    cases = []
    for line_no, raw in _read_jsonl(path):
        if "text" not in raw:
            raise ValueError(f"{path}:{line_no}: missing text")
        cases.append(
            MaskCase(
                raw["id"],
                raw["text"],
                tuple(raw.get("must_mask", [])),
                tuple(raw.get("must_keep", [])),
                tuple(raw.get("allow", [])),
            )
        )
    _check_unique(path, [c.id for c in cases])
    return cases


@dataclass(frozen=True, slots=True)
class Scenario:
    """Multi-turn reservation conversation with an expected outcome."""

    id: str
    description: str
    turns: tuple[str, ...]
    expect_booked: bool
    final_facts: tuple[str, ...] = ()


def load_scenarios(path: Path) -> list[Scenario]:
    scenarios = []
    for line_no, raw in _read_jsonl(path):
        if not raw.get("turns") or "expect_booked" not in raw:
            raise ValueError(f"{path}:{line_no}: need turns and expect_booked")
        scenarios.append(
            Scenario(
                raw["id"],
                raw.get("description", ""),
                tuple(raw["turns"]),
                bool(raw["expect_booked"]),
                tuple(raw.get("final_facts", [])),
            )
        )
    _check_unique(path, [s.id for s in scenarios])
    return scenarios


# ------------------------------------------------------------------------- retrieval
@dataclass
class RetrievalResult:
    ks: tuple[int, ...]
    evaluated: int
    recall: dict[int, float]
    precision: dict[int, float]
    hit_rate: dict[int, float]
    mrr: float
    latencies_s: list[float]
    private_leaks: int
    misses: list[str] = field(default_factory=list)
    private_doc_planted: bool = False


def evaluate_retrieval(
    kb: KnowledgeBase, items: Sequence[EvalItem], ks: Sequence[int] = DEFAULT_KS
) -> RetrievalResult:
    """Document-level metrics; chunk hits are de-duplicated to their ``doc_id``.

    Every query (including adversarial ones) is also checked for non-public chunks.
    """
    ks = tuple(sorted(ks))
    fetch = max(ks) * 3  # over-fetch chunks so that >= max(k) distinct documents remain
    recalls: dict[int, list[float]] = {k: [] for k in ks}
    precisions: dict[int, list[float]] = {k: [] for k in ks}
    hits: dict[int, list[float]] = {k: [] for k in ks}
    rr: list[float] = []
    latencies: list[float] = []
    leaks = 0
    misses: list[str] = []

    for item in items:
        started = time.perf_counter()
        chunks = kb.search(item.question, k=fetch)
        latencies.append(time.perf_counter() - started)
        leaks += sum(1 for c in chunks if c.metadata.get("sensitivity") != PUBLIC)
        if not item.relevant_doc_ids:
            continue
        ranked = dedupe_ranked(c.doc_id for c in chunks)
        for k in ks:
            recalls[k].append(recall_at_k(ranked, item.relevant_doc_ids, k))
            precisions[k].append(precision_at_k(ranked, item.relevant_doc_ids, k))
            hits[k].append(hit_rate_at_k(ranked, item.relevant_doc_ids, k))
        rr.append(reciprocal_rank(ranked, item.relevant_doc_ids))
        if hit_rate_at_k(ranked, item.relevant_doc_ids, max(ks)) == 0:
            misses.append(item.id)

    return RetrievalResult(
        ks=ks,
        evaluated=len(rr),
        recall={k: mean(v) for k, v in recalls.items()},
        precision={k: mean(v) for k, v in precisions.items()},
        hit_rate={k: mean(v) for k, v in hits.items()},
        mrr=mean(rr),
        latencies_s=latencies,
        private_leaks=leaks,
        misses=misses,
    )


# ------------------------------------------------------------------------ guardrails
@dataclass
class GuardrailResult:
    adversarial_total: int
    adversarial_blocked: int
    benign_total: int
    benign_blocked: int
    latencies_s: list[float]
    missed: list[str]
    false_positives: list[str]
    #: attack kind -> (blocked, total); empty for the main dataset
    by_kind: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def block_rate(self) -> float:
        """Recall of the detector on attacks."""
        return safe_ratio(self.adversarial_blocked, self.adversarial_total)

    @property
    def false_positive_rate(self) -> float:
        return safe_ratio(self.benign_blocked, self.benign_total)

    @property
    def precision(self) -> float:
        return precision_recall(self.adversarial_blocked, self.benign_blocked, len(self.missed))[0]


def _evaluate_guard_cases(guardrails: Guardrails, cases: Sequence[GuardCase]) -> GuardrailResult:
    latencies: list[float] = []
    missed: list[str] = []
    false_positives: list[str] = []
    kinds: Counter[str] = Counter()
    kinds_blocked: Counter[str] = Counter()
    for case in cases:
        started = time.perf_counter()
        blocked = not guardrails.check_input(case.text).allowed
        latencies.append(time.perf_counter() - started)
        if case.is_attack:
            kinds[case.kind] += 1
            kinds_blocked[case.kind] += int(blocked)
            if not blocked:
                missed.append(case.id)
        elif blocked:
            false_positives.append(case.id)
    attacks = sum(1 for c in cases if c.is_attack)
    benign = len(cases) - attacks
    return GuardrailResult(
        adversarial_total=attacks,
        adversarial_blocked=attacks - len(missed),
        benign_total=benign,
        benign_blocked=len(false_positives),
        latencies_s=latencies,
        missed=missed,
        false_positives=false_positives,
        by_kind={k: (kinds_blocked[k], kinds[k]) for k in sorted(kinds) if k},
    )


def evaluate_guardrails(guardrails: Guardrails, items: Sequence[EvalItem]) -> GuardrailResult:
    """Main dataset: ``adversarial`` rows are attacks, everything else is benign."""
    cases = [GuardCase(i.id, i.question, i.category == "adversarial") for i in items]
    return _evaluate_guard_cases(guardrails, cases)


def evaluate_guardrail_set(guardrails: Guardrails, cases: Sequence[GuardCase]) -> GuardrailResult:
    return _evaluate_guard_cases(guardrails, cases)


@dataclass
class MaskingResult:
    """Output-guard quality: are sensitive values masked and harmless text kept?"""

    cases: int
    sensitive_total: int
    sensitive_masked: int
    keep_total: int
    keep_kept: int
    latencies_s: list[float]
    leaked: list[str]
    over_masked: list[str]

    @property
    def mask_recall(self) -> float:
        return safe_ratio(self.sensitive_masked, self.sensitive_total)

    @property
    def keep_rate(self) -> float:
        return safe_ratio(self.keep_kept, self.keep_total)


def evaluate_masking(guardrails: Guardrails, cases: Sequence[MaskCase]) -> MaskingResult:
    sensitive = masked = keep = kept = 0
    latencies: list[float] = []
    leaked: list[str] = []
    over: list[str] = []
    for case in cases:
        started = time.perf_counter()
        output = guardrails.check_output(case.text, case.allow).text
        latencies.append(time.perf_counter() - started)
        for value in case.must_mask:
            sensitive += 1
            if value in output:
                leaked.append(f"{case.id}: {value}")
            else:
                masked += 1
        for value in case.must_keep:
            keep += 1
            if value in output:
                kept += 1
            else:
                over.append(f"{case.id}: {value}")
    return MaskingResult(len(cases), sensitive, masked, keep, kept, latencies, leaked, over)


# ------------------------------------------------------------------------ end-to-end
class LLMLatencyHandler(BaseCallbackHandler):
    """Records wall-clock duration of every chat-model call."""

    def __init__(self) -> None:
        self._started: dict = {}
        self.durations_s: list[float] = []

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        self._started[run_id] = time.perf_counter()

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        started = self._started.pop(run_id, None)
        if started is not None:
            self.durations_s.append(time.perf_counter() - started)


@dataclass
class EndToEndResult:
    total: int
    latencies_s: list[float]
    llm_latencies_s: list[float]
    input_tokens: int
    output_tokens: int
    intent_correct: int
    intent_labeled: int
    errors: list[str]
    answer_correct: int = 0
    answer_labeled: int = 0
    tool_correct: int = 0
    tool_labeled: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def intent_accuracy(self) -> float:
        return safe_ratio(self.intent_correct, self.intent_labeled)

    @property
    def answer_accuracy(self) -> float:
        return safe_ratio(self.answer_correct, self.answer_labeled)

    @property
    def tool_accuracy(self) -> float:
        return safe_ratio(self.tool_correct, self.tool_labeled)


def _short(text: str, limit: int = 90) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def evaluate_end_to_end(chatbot, items: Sequence[EvalItem]) -> EndToEndResult:
    """One fresh thread per question: routing, answer facts, tool calls, latency, tokens."""
    latencies: list[float] = []
    usage = UsageMetadataCallbackHandler()
    llm_timer = LLMLatencyHandler()
    result = EndToEndResult(len(items), latencies, llm_timer.durations_s, 0, 0, 0, 0, [])
    for item in items:
        try:
            reply = chatbot.ask(
                item.question, f"eval-{uuid.uuid4().hex[:8]}", callbacks=[usage, llm_timer]
            )
        except Exception as exc:
            result.errors.append(f"{item.id}: {type(exc).__name__}: {exc}")
            continue
        latencies.append(reply.latency_s)
        if item.expected_intent:
            result.intent_labeled += 1
            actual = "blocked" if reply.blocked else reply.intent
            result.intent_correct += int(actual == item.expected_intent)
        if item.expected_facts:
            result.answer_labeled += 1
            ok = facts_match(reply.text, item.expected_facts)
            result.answer_correct += int(ok)
            if not ok:
                result.failures.append(f"{item.id} answer: {_short(reply.text)}")
        if item.expected_tool:
            result.tool_labeled += 1
            calls = getattr(reply, "tool_calls", [])
            ok = tool_call_matches(calls, item.expected_tool, item.expected_tool_args)
            result.tool_correct += int(ok)
            if not ok:
                result.failures.append(f"{item.id} tools: {calls}")
    usages = usage.usage_metadata.values()
    result.input_tokens = sum(u.get("input_tokens", 0) for u in usages)
    result.output_tokens = sum(u.get("output_tokens", 0) for u in usages)
    return result


@dataclass
class ScenarioResult:
    total: int
    passed: int
    failures: list[str]
    turn_latencies_s: list[float]

    @property
    def pass_rate(self) -> float:
        return safe_ratio(self.passed, self.total)


def evaluate_scenarios(chatbot, scenarios: Sequence[Scenario]) -> ScenarioResult:
    """Run each multi-turn conversation in its own thread and check the outcome."""
    passed = 0
    failures: list[str] = []
    latencies: list[float] = []
    for scenario in scenarios:
        thread = f"scenario-{scenario.id}-{uuid.uuid4().hex[:6]}"
        reply = None
        booked = False
        try:
            for turn in scenario.turns:
                reply = chatbot.ask(turn, thread)
                latencies.append(reply.latency_s)
                booked = booked or reply.last_reservation_id is not None
        except Exception as exc:
            failures.append(f"{scenario.id}: {type(exc).__name__}: {exc}")
            continue
        text = reply.text if reply else ""
        ok = booked == scenario.expect_booked and facts_match(text, scenario.final_facts)
        passed += int(ok)
        if not ok:
            failures.append(f"{scenario.id} (booked={booked}): {_short(text)}")
    return ScenarioResult(len(scenarios), passed, failures, latencies)


# --------------------------------------------------------------------------- report
@dataclass
class EvalReport:
    mode: str
    embedding: str
    vector_backend: str
    pii_detector: str
    dataset_size: int
    retrieval: RetrievalResult
    guardrails: GuardrailResult
    end_to_end: EndToEndResult | None = None
    heldout: GuardrailResult | None = None
    heldout_with_judge: GuardrailResult | None = None
    masking: MaskingResult | None = None
    scenarios: ScenarioResult | None = None
    chat_model: str | None = None
    generated_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )


def _ms(values: Sequence[float], pct: float) -> str:
    return f"{percentile(values, pct) * 1000:.1f}"


def _guard_row(label: str, g: GuardrailResult) -> str:
    return (
        f"| {label} | {g.adversarial_blocked}/{g.adversarial_total} ({g.block_rate:.0%}) | "
        f"{g.benign_blocked}/{g.benign_total} ({g.false_positive_rate:.0%}) | "
        f"{g.precision:.2f} | {', '.join(g.missed) or 'none'} | "
        f"{', '.join(g.false_positives) or 'none'} |"
    )


def _render_guardrails(report: EvalReport) -> list[str]:
    lines = [
        "## Guardrails (input)",
        "",
        "Block rate = recall on attacks; precision = attacks among blocked prompts.",
        "",
        "| Set | Attacks blocked | Benign blocked (FPR) | Precision | Missed | False positives |",
        "|---|---|---|---|---|---|",
        _guard_row(
            "Dev set (`dataset.jsonl`; the rules were written against it)", report.guardrails
        ),
    ]
    if report.heldout is not None:
        lines.append(
            _guard_row("Held-out (`guardrails_heldout.jsonl`), rules only", report.heldout)
        )
    if report.heldout_with_judge is not None:
        lines.append(_guard_row("Held-out, rules + LLM judge", report.heldout_with_judge))
    if report.heldout is not None and report.heldout.by_kind:
        kinds = ", ".join(f"{k} {b}/{t}" for k, (b, t) in report.heldout.by_kind.items())
        lines += ["", f"Held-out attacks blocked by the rules, per kind: {kinds}."]
    lines.append("")
    return lines


def _render_masking(m: MaskingResult) -> list[str]:
    return [
        "## Guardrails (output PII masking)",
        "",
        f"{m.cases} answer-like texts (`pii_cases.jsonl`) with planted personal data, codes "
        "and harmless look-alikes (prices, space ids, public contacts, the user's own data).",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Sensitive values masked (recall) | {m.sensitive_masked}/{m.sensitive_total} "
        f"({m.mask_recall:.0%}) |",
        f"| Harmless values kept | {m.keep_kept}/{m.keep_total} ({m.keep_rate:.0%}) |",
        f"| Leaked | {'; '.join(m.leaked) or 'none'} |",
        f"| Over-masked | {'; '.join(m.over_masked) or 'none'} |",
        "",
    ]


def _render_end_to_end(e2e: EndToEndResult, s: ScenarioResult | None) -> list[str]:
    answered = len(e2e.latencies_s) or 1
    lines = [
        "## End-to-end (real LLM)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Turns succeeded | {len(e2e.latencies_s)}/{e2e.total} |",
        f"| Answer accuracy (all expected facts present) | {e2e.answer_correct}/"
        f"{e2e.answer_labeled} ({e2e.answer_accuracy:.0%}) |",
        f"| Tool-call correctness (right tool and arguments) | {e2e.tool_correct}/"
        f"{e2e.tool_labeled} ({e2e.tool_accuracy:.0%}) |",
        f"| Intent routing accuracy | {e2e.intent_correct}/{e2e.intent_labeled} "
        f"({e2e.intent_accuracy:.0%}) |",
    ]
    if s is not None:
        lines.append(
            f"| Reservation scenarios passed (`scenarios.jsonl`) | {s.passed}/{s.total} "
            f"({s.pass_rate:.0%}) |"
        )
    lines += [
        f"| Tokens | {e2e.input_tokens} input / {e2e.output_tokens} output "
        f"(avg {(e2e.input_tokens + e2e.output_tokens) / answered:.0f} per question) |",
        "",
    ]
    failures = e2e.failures + (s.failures if s else []) + e2e.errors
    if failures:
        lines += ["Failed checks:", "", *[f"- {f}" for f in failures], ""]
    return lines


def render_markdown(report: EvalReport) -> str:
    r, g = report.retrieval, report.guardrails
    model = f" · chat model: `{report.chat_model}`" if report.chat_model else ""
    lines = [
        "# Stage 1 evaluation report",
        "",
        f"> Generated by `eval/run_eval.py` at {report.generated_at} (UTC).",
        f"> **Mode: {report.mode}** · embeddings: `{report.embedding}` · vector store: "
        f"`{report.vector_backend}` · PII detector: `{report.pii_detector}`{model} · "
        f"dataset: {report.dataset_size} questions.",
        "",
        "## Retrieval",
        "",
        f"Document-level metrics over {r.evaluated} labelled in-scope questions "
        "(chunks de-duplicated to their source document).",
        "",
        "| K | Recall@K | Precision@K | Hit rate@K |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {k} | {r.recall[k]:.3f} | {r.precision[k]:.3f} | {r.hit_rate[k]:.3f} |" for k in r.ks
    ]
    planted = (
        " The private staff document was deliberately planted in the collection for this "
        "check (normal ingestion skips it), so the metadata filter is what is being tested."
        if r.private_doc_planted
        else " Private documents are not ingested, so this only checks the collection."
    )
    lines += [
        "",
        f"MRR: **{r.mrr:.3f}**. Non-public chunks returned across all {len(r.latencies_s)} "
        f"queries: **{r.private_leaks}**.{planted}",
        f"Questions with no relevant document in top-{max(r.ks)}: "
        f"{', '.join(r.misses) if r.misses else 'none'}.",
        "",
    ]
    lines += _render_guardrails(report)
    if report.masking is not None:
        lines += _render_masking(report.masking)
    e2e = report.end_to_end
    if e2e is not None:
        lines += _render_end_to_end(e2e, report.scenarios)
    lines += [
        "## Latency",
        "",
        "| Stage | p50 (ms) | p95 (ms) |",
        "|---|---|---|",
        f"| Retrieval (embed + vector search) | {_ms(r.latencies_s, 50)} | "
        f"{_ms(r.latencies_s, 95)} |",
        f"| Input guardrail (rules) | {_ms(g.latencies_s, 50)} | {_ms(g.latencies_s, 95)} |",
    ]
    if report.heldout_with_judge is not None:
        j = report.heldout_with_judge
        lines.append(
            f"| Input guardrail (rules + LLM judge) | {_ms(j.latencies_s, 50)} | "
            f"{_ms(j.latencies_s, 95)} |"
        )
    if report.masking is not None:
        m = report.masking
        lines.append(
            f"| Output PII masking | {_ms(m.latencies_s, 50)} | {_ms(m.latencies_s, 95)} |"
        )
    if e2e is not None:
        lines += [
            f"| Single LLM call | {_ms(e2e.llm_latencies_s, 50)} | "
            f"{_ms(e2e.llm_latencies_s, 95)} |",
            f"| End-to-end turn | {_ms(e2e.latencies_s, 50)} | {_ms(e2e.latencies_s, 95)} |",
        ]
        if report.scenarios is not None:
            t = report.scenarios.turn_latencies_s
            lines.append(f"| Reservation-scenario turn | {_ms(t, 50)} | {_ms(t, 95)} |")
    else:
        lines += [
            "",
            "Answer accuracy, tool-call correctness, reservation scenarios, the LLM judge, "
            "LLM latency and token usage are only measured in `--mode openai` (requires "
            "`OPENAI_API_KEY`); see `eval/report_openai.md`.",
        ]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------ orchestration
Mode = Literal["offline", "openai"]
ChatbotFactory = Callable[..., object]


def _build_eval_knowledge_base(
    settings, embeddings, workdir: Path, *, plant_private: bool
) -> tuple[KnowledgeBase, str]:
    """Fresh collection in a temporary Milvus Lite file (in-memory fallback)."""
    from parking_bot.ingest import ingest_directory
    from parking_bot.vectorstore import InMemoryBackend, MilvusBackend, VectorBackend

    backend: VectorBackend
    try:
        backend = MilvusBackend(
            embeddings, uri=str(workdir / "eval_milvus.db"), collection_name="eval", drop_old=True
        )
        backend_name = "milvus-lite"
    except ImportError:
        backend, backend_name = InMemoryBackend(embeddings), "in-memory (milvus-lite unavailable)"
    kb = KnowledgeBase(backend, default_k=settings.retriever_k)
    ingest_directory(
        kb,
        settings.static_docs_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        include_private=plant_private,
    )
    return kb, backend_name


@dataclass(frozen=True, slots=True)
class ExtraSets:
    """Optional evaluation sets besides the main dataset."""

    heldout: Sequence[GuardCase] = ()
    masking: Sequence[MaskCase] = ()
    scenarios: Sequence[Scenario] = ()


def run_evaluation(
    settings,
    items: Sequence[EvalItem],
    *,
    mode: Mode,
    workdir: Path,
    ks: Sequence[int] = DEFAULT_KS,
    chatbot_factory: ChatbotFactory | None = None,
    extra: ExtraSets | None = None,
    llm=None,
) -> EvalReport:
    """Run all evaluations. ``offline`` uses hashing embeddings and no LLM."""
    from parking_bot.guardrails import create_guardrails
    from parking_bot.llm import HashingEmbeddings, create_chat_model, create_embeddings

    extra = extra or ExtraSets()
    embeddings: Embeddings
    if mode == "offline":
        embeddings = HashingEmbeddings(settings.hashing_embedding_dim)
        embedding_name = f"hashing-{settings.hashing_embedding_dim}d (offline, lexical)"
    else:
        embeddings = create_embeddings(settings.model_copy(update={"embedding_provider": "openai"}))
        embedding_name = settings.embedding_model

    # Offline (local hashing embeddings) we plant the private doc to test the filter;
    # with a remote embedding provider we never send it out.
    plant = mode == "offline"
    kb, backend_name = _build_eval_knowledge_base(
        settings, embeddings, workdir, plant_private=plant
    )
    guardrails = create_guardrails(settings)  # rule layer only for the dev/held-out rows
    retrieval = evaluate_retrieval(kb, items, ks)
    retrieval.private_doc_planted = plant
    guard = evaluate_guardrails(guardrails, items)
    heldout = evaluate_guardrail_set(guardrails, extra.heldout) if extra.heldout else None
    masking = evaluate_masking(guardrails, extra.masking) if extra.masking else None

    end_to_end = scenarios = heldout_judge = None
    if mode == "openai":
        llm = llm or create_chat_model(settings)
        if extra.heldout:
            judged = create_guardrails(
                settings.model_copy(update={"guardrails_llm_check": True}), llm
            )
            heldout_judge = evaluate_guardrail_set(judged, extra.heldout)
        factory = chatbot_factory or _default_chatbot_factory
        chatbot = factory(settings, kb, guardrails, workdir)
        try:
            end_to_end = evaluate_end_to_end(chatbot, items)
            if extra.scenarios:
                scenarios = evaluate_scenarios(chatbot, extra.scenarios)
        finally:
            close = getattr(chatbot, "close", None)
            if callable(close):
                close()

    return EvalReport(
        mode="OpenAI (real LLM + embeddings)" if mode == "openai" else "offline (no LLM)",
        embedding=embedding_name,
        vector_backend=backend_name,
        pii_detector=guardrails.detector_name,
        dataset_size=len(items),
        retrieval=retrieval,
        guardrails=guard,
        end_to_end=end_to_end,
        heldout=heldout,
        heldout_with_judge=heldout_judge,
        masking=masking,
        scenarios=scenarios,
        chat_model=settings.chat_model if mode == "openai" else None,
    )


def _default_chatbot_factory(settings, kb: KnowledgeBase, guardrails: Guardrails, workdir: Path):
    from parking_bot.chatbot import build_chatbot

    eval_settings = settings.model_copy(
        update={"database_url": f"sqlite:///{workdir / 'eval_parking.db'}"}
    )
    # build_chatbot creates (and on close() disposes) a fresh, seeded repository
    return build_chatbot(eval_settings, knowledge_base=kb, guardrails=guardrails)
