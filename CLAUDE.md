# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Course assignment: a parking-reservation chatbot (fictional "CityPark Central") built with Python, LangChain, LangGraph, RAG and Milvus, delivered in stages.
- `stage1/` — RAG chatbot: info answers, reservation intake, guardrails, evaluation. **Implemented.**
- `stage2/` — human-in-the-loop admin agent (package `parking_admin`): second LangChain agent, FastAPI admin API, console/Telegram notifier, LangGraph `interrupt()` → `Command(resume=...)`. **Implemented.** It depends on `stage1` as an installed package (`pip install -e ../stage1`) — never copy stage 1 code into it.
- `stage3/` — MCP export (package `parking_mcp`): approved reservations are written to a text file (`Name | Car Number | Reservation Period | Approval Time`) by a secured MCP server (official `mcp` SDK, FastMCP, streamable HTTP). **Implemented.** Depends on stages 1 and 2 as installed packages (`pip install -e "../stage1[nlp]" && pip install -e ../stage2`).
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

## Commands (run from `stage2/`)

Install order matters: stage 1 first (it is a dependency), then stage 2. Either a `stage2/.venv` or stage 1's venv works.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e "../stage1[nlp]" && pip install -e ".[dev]"
cp .env.example .env                          # ADMIN_API_KEY (>= 16 random chars); OPENAI_API_KEY is read from stage1/.env

parking-admin demo --offline --scenario approve|reject|timeout   # single process, no key (scripted LLMs, real tool loop)
parking-admin init-db                         # schema + seed of the shared DB (idempotent, parallel-safe)
parking-admin serve                           # admin API (:8000, /docs) + worker; needs ADMIN_API_KEY
parking-admin chat --debug                    # customer chat that waits for the admin (needs OPENAI_API_KEY)
parking-admin pending | parking-admin decide 7 approve|reject [--reason ...]

pytest && pytest --cov                        # fully offline (incl. a cross-process test with real subprocesses), floor 90%
ruff check . && ruff format --check . && mypy
python eval/run_hitl_eval.py --mode offline   # 8 HITL scenarios with named checks → eval/report.md (generated, never hand-edited)
```

From repo root (ADMIN_API_KEY in `stage2/.env`, MCP_API_KEY in `stage3/.env`, read via `env_file`; compose does not set them): `docker compose up -d admin-api` (runs the one-shot `db-init` first and starts `mcp-server`; `admin-api` now runs the stage 3 image with `serve-admin`), `docker compose run --rm hitl-chat`; check with `docker compose config -q`. `stage2/Dockerfile` and `stage3/Dockerfile` build from the repo root (`docker build -f stage3/Dockerfile .`, root `.dockerignore`).

## Commands (run from `stage3/`)

Install order: stage 1, stage 2, stage 3. Use a `stage3/.venv` (created with `python3`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e "../stage1[nlp]" && pip install -e ../stage2 && pip install -e ".[dev]"
cp .env.example .env                          # MCP_API_KEY (>= 32 random chars, != ADMIN_API_KEY)

parking-mcp demo --offline --scenario approve|reject|timeout|mcp-down   # single process, no key
parking-mcp serve-mcp [--transport stdio]     # MCP server (127.0.0.1:8765, writes MCP_OUTPUT_FILE)
parking-mcp serve-admin                       # stage 2 admin API + worker + exporter extension
parking-mcp init-db | exports | flush | retry ID | backfill --since DATE | check
parking-mcp rotate-output [--accept-external-change]   # archive the file (server side), keys carried over

pytest && pytest --cov                        # offline (incl. cross-process + stdio subprocess tests), floor 90%
ruff check . && ruff format --check . && mypy && bandit -q -r src -ll
python eval/run_mcp_eval.py --mode offline    # 13 scenarios with named checks -> eval/report.md (generated)
```

CI (`.github/workflows/ci.yml`) is a matrix over `stage: [stage1, stage2, stage3]` × Python 3.11/3.12: ruff lint + format, mypy, pytest with coverage floor; stage 1 also checks that presidio/milvus tests were not skipped and runs the offline eval; stage 2 installs `../stage1[nlp]` first and runs the three offline demo scenarios + offline HITL eval; stage 3 installs `../stage1[nlp]` and `../stage2` first, runs the four offline demos, the offline MCP eval, a `serve-mcp` smoke (`/health`, 401, `rotate-output`) and bandit. Docker job builds all three images (stage 2 smoke: `demo --offline`, `serve` `/health`; stage 3: `demo --offline --scenario mcp-down`, `serve-mcp` `/health` + 401; `docker compose config` for stages 2 and 3).

## Architecture (stage1, package `parking_bot` in `src/`)

**Composition root:** `chatbot.py`. `build_chatbot(settings, llm=..., embeddings=..., knowledge_base=..., repository=..., guardrails=..., checkpointer=..., clock=...)` wires everything; every dependency is injectable, which is how tests run offline. `ParkingChatbot.ask(message, thread_id)` is the single entry point used by the CLI, the eval runner and stage 2's `HitlChatbot` (which wraps it). It redacts card numbers/IBANs/SSNs *before* invoking the graph so they never reach the checkpointer, and returns a `BotReply` dataclass.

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
- Output (`pii.py`): Presidio + custom `CAR_PLATE` (needs context words; lowercase only with hyphen; space ids like `G-EV1` excluded) and `ACCESS_CODE` recognizers + regex backstop (e-mail, phone incl. context-gated local numbers, Luhn-checked cards). The current user's own name/plate (whole tokens only; a detector span lying fully inside an occurrence of the user's own value also counts, so three-part plates like `AB-123-CD` stay intact) and public contacts are allow-listed. Falls back to regex backend if the spaCy model is missing.
- Events are logged with entity types/rule names only, never values.

**Evaluation:** metric functions in `src/parking_bot/evaluation/metrics.py` (importable/testable), runner in `evaluation/runner.py`; `eval/run_eval.py` is a thin script. Inputs in `eval/`: `dataset.jsonl` (retrieval labels, `expected_facts` regexes, `expected_tool`/`expected_tool_args`), `guardrails_heldout.jsonl`, `pii_cases.jsonl`, `scenarios.jsonl` (multi-turn bookings). Retrieval metrics are document-level (chunk hits de-duplicated to `doc_id`). `eval/report.md` (offline) and `eval/report_openai.md` must only be generated from an actual run and state their mode — don't hand-edit numbers. `BotReply.tool_calls` lists the tools called in the turn.

**Stage 2 extension points in stage 1** (additive, backwards compatible): `Reservation` has nullable `decided_at`, `decided_by`, `decision_reason`, `user_notified_at` (`db/session.ensure_columns` adds missing nullable columns to old DBs on `init_db`); `ReservationRecord` carries them (+ `created_at`, set from the app clock in `create_reservation(now=...)`); `db/admin_repository.ReservationAdminRepository` holds the *privileged* cross-customer queries (`decide` = CAS under `BEGIN IMMEDIATE`, `mark_user_notified` CAS) and must never be given to the customer chatbot's tools; `build_chatbot(graph_builder=...)` lets stage 2 wrap the graph; file SQLite uses `busy_timeout` + `journal_mode=WAL` and `hide_parameters=True`; schema set-up (`init_db`, `ensure_columns`, stage 2's `EscalationStore.ensure_schema`) goes through `db.run_schema_transaction` (`BEGIN IMMEDIATE` + lock retries) so parallel cold starts on one file neither fail nor seed twice (subprocess regression test in `tests/test_db.py`); `ReservationStateError.describe()` gives the human text (`CONFLICT` = double booking); `parking_bot` ships `py.typed`.

## Architecture (stage2, package `parking_admin` in `src/`)

- `hitl_graph.py`: parent graph `START → chat (compiled stage 1 graph as subgraph) → [new last_reservation_id ≠ escalated_id] → queue_for_admin (outbox INSERT) → await_admin (interrupt) → END`. Nothing with side effects before `interrupt()` (the node re-runs on resume). `HitlState` extends `ChatState`; payloads/resume values are JSON (`ResumeSignal{kind: decided|timeout|detached, reservation_id}`).
- `chatbot.py` `HitlChatbot` (built by `build_hitl_chatbot`, same injectables as `build_chatbot` + `store`, `admin_repo`): `ask` = per-thread lock → `collect_notices` (resume if decided/timed out — the chat also marks the timeout itself from `queued_at`; DB-backed notices, CAS-claimed = at most once) → if paused: only `is_status_question` (narrow regex: "#7", "status of my booking", "has the admin decided") that passes `guardrails.check_input` gets the deterministic status reply, anything else resumes `detached` first → `inner.ask`. Only the chat process resumes graphs; one chat process per checkpoint DB.
- `service.py` `AdminService` (keyword-only ctor; `create_admin_service(settings)` wires it): `dispatch_queued` (leased claim → notifier; back-off capped at `ADMIN_RETRY_MAX_BACKOFF_S`, never given up; `failed` after `ADMIN_MAX_SEND_ATTEMPTS` = ERROR log + `/health` `degraded`, still retried), `decide`, `sweep` (reminder, timeout mark, optional auto-reject that skips human-won races), `handle_admin_text`: `parse_command` (explicit, id-bearing commands → `build_admin_tools` incl. `record_decision`; `confirm <id>` applies a stored proposal) else, with an LLM, the agent loop with `build_agent_tools` (read tools + `propose_decision`, which only stores an in-memory `DecisionProposal` with TTL `ADMIN_PROPOSAL_TTL_S`), else help text. `health()` public (status/version), `health_details()` behind the key.
- `admin_agent.py`: outbound messages are templates (`messages.py`, sanitised via `sanitize.py`); `parse_command` = strict regex for `approve|reject|confirm <id>`, `list`, `help` (bare ok/yes/no and id-less decisions are never commands); `AdminAgent.run(text, tools)` = bounded ReAct loop (`llm.bind_tools`, ≤ `max_rounds` rounds, ≤5 calls/round, then `tool_choice="none"`; unknown tool/bad args → error ToolMessage; any exception → `failed`, never a guess). The LLM can never record a decision — only propose; the human confirms by id.
- `store.py` `EscalationStore`: stage-2-owned `escalations` table (own `DeclarativeBase`, `ensure_schema`), all updates CAS.
- `api.py` `create_app(service, settings, start_worker=True, inbound=None)`: `X-API-Key` (hmac compare) on `/admin/*`; domain errors → 404/409/410. `worker.py` runs dispatch+sweep and Telegram long polling in daemon threads.
- `notifier/`: `Notifier`/`InboundSource` protocols, `ConsoleNotifier` (default), `TelegramNotifier` (httpx, injectable client; tests use `httpx.MockTransport` via `tests/fakes.FakeTelegram`).
- `config.py` `AdminSettings(Settings)` reads `stage1/.env`, `stage2/.env`, `./.env`; own checkpoint file `stage2/var/hitl_checkpoints.db`. `offline.py` has `ScriptedChatModel` (supports `bind_tools`, honours `tool_choice="none"`, `with_structured_output`), `ScriptedBrain` (customer turns) and `ScriptedAdminBrain` (emits real tool calls for the admin agent) used by demo, eval and tests.

## Architecture (stage3, package `parking_mcp` in `src/`)

- Flow: `AdminService.decide` commits → stage 2 extension hook → `ReservationExporter.on_decision` enqueues into `reservation_exports` (stage-3-owned table, `outbox.ExportStore`, CAS + lease + back-off reusing `parking_admin.store.backoff`) → worker tick (`AdminService.tick_extensions`) → `reconcile()` (approved with `decided_at` in the lookback, `thread_id != "seed"`, not queued) + `dispatch_once()` (claims one row at a time, stops at the first transient failure) → `writers.McpReservationWriter` (SDK `ClientSession` + `streamable_http_client`, Bearer key, checks `tools/list == [record_confirmed_reservation]` once) → MCP server.
- `server.py`: `FastMCP(stateless_http=True, json_response=True)`, exactly one async tool `record_confirmed_reservation(reservation_id, name, car_number, period_start, period_end, approved_at)` returning the pydantic `WriteResult` (structured content); blocking sink call via `anyio.to_thread.run_sync`; `ToolError(<code>)` only; `/health` custom route. `create_asgi_app` → `ServerApp(app=security chain, inner, mcp, sink)`; `ServerApp.lifespan()` starts the SDK session manager (only once per app instance → the in-process demo/tests create a fresh app per client exchange around the same sink: `demo.InProcessMcpServer`, which also has a `down` outage toggle).
- `security.py` (pure ASGI, outermost first): `HostOriginGuard` (421/403; `host:*` matches a numeric port only) → `MethodGuard` (only `POST /mcp`, `GET /health`) → `BearerAuthMiddleware` (headers only, so no body is read before auth; sha256 digests + `hmac.compare_digest`, `MCP_API_KEY_PREVIOUS` for rotation; key checked first — a valid key always passes, wrong keys use a per-client failure bucket → 401, then 429) → `RateLimitMiddleware` (global bucket for authenticated calls) → `BodyLimitMiddleware` (buffers ≤ max, 413 incl. chunked). `/health` is served by `server.HealthProbe` (cached `sink.check`, 5 s TTL, reason only logged). Start-up refusals in `config.py` (`require_mcp_key`: ≥32 chars, placeholders, ≠ admin key; `check_server_settings`: non-loopback bind needs `MCP_ALLOWED_HOSTS`, no symlink/dir output).
- `formatting.py` (server side only): `clean_field` (stage 2 sanitize) + formula guard + `\`/`|` escaping, `format_line`/`parse_line`; times printed **as sent** (no conversion into the server's `TIMEZONE`, which the server does not use): period without offset, approval time with offset.
- `sink.py` `ReservationFileSink`: `threading.Lock` + `filelock` on `<file>.lock`, write-ahead intent journal `<file>.journal` (v2: `id, key, fp, off, len, pre, sha`; v1 records still read) fsync'd before a single `O_APPEND|O_NOFOLLOW` write + fsync; repair of the last intent (torn → truncate, truncated/moved file / hash mismatch → `IntegrityError`). Idempotency key = `(id, approval wall clock)` (`approval_key`), content = `fingerprint` (structured fields, no offsets): same key + same fp → `duplicate`, same key + other fp → `ConflictError`, same id + other key → new line (recreated DB). Committed keys are indexed incrementally; the cache is reset when the journal inode changes. `rotate(accept_external_change=...)` archives file + journal as `<file>.<UTC>` and writes a new journal of `carried` key records; `fault` hook (`after_intent|mid_write|after_write`) for crash tests.
- `writers.py`: `ReservationWriter` protocol, `WriteError(code, permanent)`, `McpReservationWriter` (sync facade: `anyio.run` per call, injectable `http_client_factory` async context manager), `DirectFileWriter` (same sink class), `FallbackWriter`; `create_writer(settings)` by `MCP_EXPORT_MODE` (`mcp|file|off`), warns on plain `http://` to a non-private host (`config.is_private_endpoint`). `config.get_mcp_settings` honours `MCP_ENV_FILES` (comma list or `none`; the cross-process tests use `none` to stay hermetic).
- `wiring.py` `create_admin_with_export` / `create_admin_app` (stage 2 `create_app` + `api.add_export_routes`: `GET /admin/exports`, `POST /admin/exports/{id}/retry`); `cli.py` `parking-mcp`; `demo.py`, `evaluation.py` (+ `eval/run_mcp_eval.py`, report generated only).
- Stage 2 hook (`parking_admin/extensions.py`): `AdminExtension` protocol (`name`, `on_decision`, `tick`, `health`); `AdminService(extensions=...)`/`service.extensions`; called after the commit for applied decisions and replays; exceptions logged by type only; `Worker.run_once` runs `tick_extensions` third; `health()` degraded if any extension is.

## Gotchas

- Vector DB env var is `VECTOR_DB_URI` / `VECTOR_DB_TOKEN`, **not** `MILVUS_URI` — pymilvus reads `MILVUS_URI` itself and rejects Milvus Lite file paths. File path = Milvus Lite (default `var/milvus_lite.db`); `http://host:19530` = Milvus server.
- `EMBEDDING_PROVIDER=hashing` gives offline lexical embeddings (demo/CI only).
- Tests use the scripted fake in `tests/fakes.py` because `GenericFakeChatModel` lacks `bind_tools`/`with_structured_output`. Tests marked `presidio` / `milvus` skip automatically when those deps are unavailable (CI fails if they skip).
- `ResourceWarning` is an error in pytest: dispose engines (`engine_factory` fixture, `ParkingRepository.close()`, `ParkingChatbot.close()`, `close_checkpointer`).
- Ruff ignores `PLC0415` deliberately: heavy optional deps (OpenAI, Milvus, spaCy) are imported lazily — keep that pattern.
- Verified locally: the OpenAI path (`eval/report_openai.md`), the Docker image (build + `ingest`) and the compose `stage1-ingest` service against Milvus standalone. Stage 2: offline demo, the automated cross-process test (`tests/test_cross_process.py`: chat subprocess + `parking-admin serve` subprocess + restarted chat on one SQLite file and a SQLite checkpoint), `docker-compose config`, an earlier Docker image check (`demo --offline`, healthcheck), and one real `gpt-4o-mini` run of the tool-calling admin agent (correct tools, "ok" → clarifying question, conditional approval refused, nothing recorded before `confirm`). Stage 3: offline demos (all four scenarios), the cross-process tests (`serve-mcp` SIGKILL + restart → `duplicate`; `serve-admin` + `serve-mcp` subprocesses, REST approval → line), the stdio transport, the stage 3 Docker image build (Colima, legacy builder) with `demo --offline` and a read-only `serve-mcp` container (`/health`, 401, a real write + duplicate), `docker-compose config -q` — the Docker checks were done before the review fixes (id + approval-time key, `rotate-output`, key-first auth, cached `/health`) and not repeated after them. GitHub Actions, real Telegram, `docker compose up` of the compose file, `eval/run_mcp_eval.py --mode openai` have not been run. A real end-to-end run with gpt-4o-mini (stage 1 chat + guardrails, `parking-admin chat`, admin agent `confirm N`, REST approve/reject, MCP outage → one line; see `stage3/README.md` "Real run") was done on 2026-12-04 and found the PERSON-span bug now fixed in `guardrails/pii.py` (`_clip_person_at_newline`).
- Stage 3: pin `mcp>=1.27,<2` (2.x is a rewrite); use `streamable_http_client(url, http_client=...)` (the old `streamablehttp_client` is deprecated); a tool must return a pydantic model to get `structuredContent`; FastMCP runs sync tools on the event loop (keep the tool async + `to_thread`); never log tool arguments or tool error texts (SDK validation errors echo input values); `StreamableHTTPSessionManager.run()` works once per app instance; seed rows are `APPROVED` with `decided_at IS NULL` (never export them); the in-memory test engine (`StaticPool`) shares one connection between threads, so concurrency tests need a file database; the Write tool turns `\u200b`-style escapes into raw characters — use `\N{ZERO WIDTH SPACE}`.
- Stage 2 tests: `tests/fakes.py` (`FakeBrain`, `FakeClock`, `make_reservation`, `book`, `FakeTelegram`), `tests/conftest.make_settings(tmp_path, **overrides)` (`API_KEY` is ≥16 chars: `create_app` refuses short/placeholder keys), `tests/chat_process.py` (the chat subprocess of the cross-process test); never write `\u` escapes through shell heredocs (they turn into raw control characters, ruff PLE2502) — use `\N{...}`.
