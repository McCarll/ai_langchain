# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Course assignment: a parking-reservation chatbot (fictional "CityPark Central") built with Python, LangChain, LangGraph, RAG and Milvus, delivered in stages.
- `stage1/` — RAG chatbot: info answers, reservation intake, guardrails, evaluation. **Implemented.**
- `stage2/` — human-in-the-loop admin agent (second LangChain agent, REST/Telegram notifier, LangGraph `interrupt()` → `Command(resume=...)`). Placeholder only; it must depend on `stage1` as a package (`pip install -e ../stage1`), not copy its code.
- `PLAN.md` — the working implementation plan and requirements map. Read it before starting a stage.

## Repo rules (from the owner)

- Never `git commit`, `git push` or `git add` unless explicitly asked.
- `PLAN.md` must never be committed, pushed, or added to `.gitignore` (or `.git/info/exclude`). When staging, list files by name rather than `git add .`.
- LLM provider is OpenAI (`langchain-openai`), configured via `.env`.

## Commands (run from `stage1/`)

Requires Python ≥3.11. On macOS `pip` may not exist — use a venv:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,nlp]"          # nlp = spaCy en_core_web_sm for Presidio
cp .env.example .env                 # set OPENAI_API_KEY

python -m parking_bot.cli ingest             # seed SQL + embed docs into Milvus (idempotent)
python -m parking_bot.cli ingest --rebuild   # required after changing embedding model/provider (dimension changes)
python -m parking_bot.cli chat --debug       # REPL: /new, /debug, /quit; --thread-id to resume

pytest                                       # fully offline, no key/network needed
pytest tests/test_graph.py -q                # one module
pytest tests/test_graph.py::test_name -q     # one test
pytest -m "not presidio and not milvus"      # skip heavy-dependency tests
pytest --cov                                 # coverage floor 90% (pyproject)
ruff check . && ruff format --check .        # CI runs both
mypy                                         # type check (config in pyproject)

python eval/run_eval.py --mode offline       # hashing embeddings, no LLM → eval/report.md
python eval/run_eval.py --mode openai        # real LLM + embeddings → eval/report_openai.md (needs key)
```

From repo root: `docker compose up -d milvus && docker compose run --rm stage1 chat` (the one-shot `stage1-ingest` service runs first). With Colima use `docker-compose`.

CI (`.github/workflows/ci.yml`) is a matrix over stages × Python 3.11/3.12 (`stage: [stage1]` — add `stage2` there): ruff lint + format, mypy, pytest with coverage floor, a check that presidio/milvus tests were not skipped, offline eval smoke run, Docker build + `ingest` smoke run.

## Architecture (stage1, package `parking_bot` in `src/`)

**Composition root:** `chatbot.py`. `build_chatbot(settings, llm=..., embeddings=..., knowledge_base=..., repository=..., guardrails=..., checkpointer=..., clock=...)` wires everything; every dependency is injectable, which is how tests run offline. `ParkingChatbot.ask(message, thread_id)` is the single entry point used by the CLI, eval runner and (planned) the stage 2 API. It redacts card numbers/IBANs/SSNs *before* invoking the graph so they never reach the checkpointer, and returns a `BotReply` dataclass.

**Graph** (`graph/graph.py`, nodes in `graph/nodes.py` on `ChatbotNodes`, deps in `GraphDependencies`):
```
START → guard_input ─blocked→ END
          └ok→ classify_intent ─info→ retrieve → info_agent ⇄ info_tools(ToolNode) ─┐
                                ├reservation→ reservation ─────────────────────────┤
                                └smalltalk→ smalltalk ─────────────────────────────┴→ guard_output → END
```
- `classify_intent` uses `with_structured_output(IntentDecision)` with keyword fallback; a pending confirmation keeps the user in the reservation flow.
- `info_agent` answers only from retrieved context + SQL tools (`tools.py`); tool rounds are capped (`max_tool_rounds`), then `tool_choice="none"` forces a final answer.
- `info_agent` tools (`tools.py`): `check_availability` with no start/end means "now .. now + `AVAILABILITY_WINDOW_MINUTES`" (computed in code, never by the LLM; `date` only = that day's opening hours) and always echoes the window; `get_my_reservations` reads `thread_id` from the run config (not an LLM argument).
- `reservation` node: `with_structured_output(ReservationExtraction)` → merge into draft → `ReservationValidator` (`reservation.py`: future start, opening hours, min/max duration, DST-safe times, availability, per-thread active-booking cap) → ask for missing fields or show summary → on "yes", re-validate, then `ParkingRepository.create_reservation` with status `pending`. A plain "yes" without date/time text keeps the summarised period even if the extractor re-emits dates; leaving the flow (info question) resets `awaiting_confirmation`. Reply texts are deterministic templates; only extraction/routing use the LLM.
- `graph/state.py`: state is plain JSON-serialisable dicts so `SqliteSaver` can persist it per `thread_id`. Keep it that way when adding fields.

**Data split:** static docs (`data/static/*.md` with front matter incl. `sensitivity`) → Milvus via `ingest.py` (chunk IDs `doc_id:index:sha256`, upsert + stale-chunk deletion, chunks of deleted files removed; `private` docs are skipped, i.e. never embedded). Dynamic data (spaces, prices, hours, reservations) → SQLite via SQLAlchemy (`db/models.py`, money as `Decimal`; `db/repository.py` returns DTOs; `db/session.py` seeds reference data from `data/seed.sql` once and re-places the fictional demo bookings relative to the local "today" on every start). `vectorstore.py` exposes `KnowledgeBase` over Milvus or an in-memory backend.

**Concurrency:** `create_reservation` runs check + insert in one write-locked transaction: SQLite gets `BEGIN IMMEDIATE` via the `sqlite_begin` execution option (engine hooks in `db/session.py` turn off pysqlite's own transaction handling), server DBs lock the candidate `spaces` rows with `FOR UPDATE`. `tests/test_db.py` has a threaded regression test.

**Guardrails** (`guardrails/`, facade in `service.py`, created by `create_guardrails`):
- Data layer: `staff_notes.md` is `sensitivity: private` and is not ingested; retrieval is an allow-list `sensitivity == "public"` (fail-closed) in the Milvus expression and again in Python. SQL tools expose only counts/tariffs and the current thread's own bookings; nothing looks up reservations by name/plate.
- Input (`injection.py`): regex rules over normalised text (NFKC, zero-width removed, homoglyphs/leetspeak folded, whitespace collapsed) + optional LLM judge (`GUARDRAILS_LLM_CHECK`, fails open). Rules are tuned on the dev set (`eval/dataset.jsonl`); `eval/guardrails_heldout.jsonl` is held out — never tune rules on it.
- Output (`pii.py`): Presidio + custom `CAR_PLATE` (needs context words; lowercase only with hyphen; space ids like `G-EV1` excluded) and `ACCESS_CODE` recognizers + regex backstop (e-mail, phone incl. context-gated local numbers, Luhn-checked cards). The current user's own name/plate (whole tokens only) and public contacts are allow-listed. Falls back to regex backend if the spaCy model is missing.
- Events are logged with entity types/rule names only, never values.

**Evaluation:** metric functions in `src/parking_bot/evaluation/metrics.py` (importable/testable), runner in `evaluation/runner.py`; `eval/run_eval.py` is a thin script. Inputs in `eval/`: `dataset.jsonl` (retrieval labels, `expected_facts` regexes, `expected_tool`/`expected_tool_args`), `guardrails_heldout.jsonl`, `pii_cases.jsonl`, `scenarios.jsonl` (multi-turn bookings). Retrieval metrics are document-level (chunk hits de-duplicated to `doc_id`). `eval/report.md` (offline) and `eval/report_openai.md` must only be generated from an actual run and state their mode — don't hand-edit numbers. `BotReply.tool_calls` lists the tools called in the turn.

## Gotchas

- Vector DB env var is `VECTOR_DB_URI` / `VECTOR_DB_TOKEN`, **not** `MILVUS_URI` — pymilvus reads `MILVUS_URI` itself and rejects Milvus Lite file paths. File path = Milvus Lite (default `var/milvus_lite.db`); `http://host:19530` = Milvus server.
- `EMBEDDING_PROVIDER=hashing` gives offline lexical embeddings (demo/CI only).
- Tests use the scripted fake in `tests/fakes.py` because `GenericFakeChatModel` lacks `bind_tools`/`with_structured_output`. Tests marked `presidio` / `milvus` skip automatically when those deps are unavailable (CI fails if they skip).
- `ResourceWarning` is an error in pytest: dispose engines (`engine_factory` fixture, `ParkingRepository.close()`, `ParkingChatbot.close()`, `close_checkpointer`).
- Ruff ignores `PLC0415` deliberately: heavy optional deps (OpenAI, Milvus, spaCy) are imported lazily — keep that pattern.
- Verified locally: the OpenAI path (`eval/report_openai.md`), the Docker image (build + `ingest`) and the compose `stage1-ingest` service against Milvus standalone. GitHub Actions has not been run yet.
