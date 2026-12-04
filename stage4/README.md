# Stage 4: one LangGraph for the whole pipeline

Stages 1-3 worked, but as three separate pieces: the stage 2 graph stopped at the
administrator's decision, and the stage 3 export ran in a worker hook outside any graph.
Stage 4 puts the whole flow into **one LangGraph**:

```
customer message -> chat (stage 1 RAG + booking, subgraph) -> queue_for_admin
  -> await_admin (interrupt; the admin agent + a human decide)
  -> record_reservation (stage 3 exporter -> MCP server -> file) -> END
```

The graph runs in a single orchestrator process (`parking-pipeline serve`). That process
also serves the customer chat API, the stage 2/3 admin API, the worker and a *resumer*,
which continues a paused graph as soon as a decision is stored.

Package `parking_pipeline` depends on `parking_bot` (stage 1), `parking_admin` (stage 2) and
`parking_mcp` (stage 3) as installed packages. No code from those stages is copied.

| Assignment requirement | Where it is solved |
|---|---|
| Orchestrate all components with LangGraph | `graph.py`: one `StateGraph` with the stage 1 graph as subgraph, stage 2's escalation nodes (reused by subclassing) and the recording node |
| Node for user interaction (RAG + chatbot) | `chat` = stage 1 graph (guardrails, intent routing, retrieval, tools, reservation intake), unchanged |
| Node for administrator approval | `queue_for_admin` + `await_admin` (stage 2 `HitlNodes`: outbox INSERT, `interrupt()`), decision by the admin agent / REST / Telegram |
| Node for data recording | `record_reservation` -> `RecordingGateway` -> stage 3 `ReservationExporter.export_one` -> MCP server; `defer_recording` if the server is unreachable |
| Test the entire workflow | `tests/test_integration.py` (14 named scenarios through the real graph + `AdminService` + MCP server app), `tests/test_cross_process.py` (real processes, kill -9, restart), `eval/report.md` |
| Load tests: chatbot, admin confirmation, MCP recording, end to end | `parking_pipeline.loadtest` + `eval/run_load_test.py` -> [`eval/load_report.md`](eval/load_report.md) (scenarios A1-D1) |
| Documentation: architecture, agent and server logic, setup and deployment | this file |
| pytest >= 2 tests per module, CI/CD | `tests/` (133 tests, 94.8% coverage), `.github/workflows/ci.yml` (stage4 job + Docker job) |

## Contents

- [Architecture](#architecture)
- [The graph](#the-graph)
- [Agent logic](#agent-logic)
- [Server logic and exactly-once recording](#server-logic-and-exactly-once-recording)
- [Failure handling](#failure-handling)
- [Setup](#setup)
- [Usage](#usage)
- [Deployment (Docker Compose)](#deployment-docker-compose)
- [Operations and recovery](#operations-and-recovery)
- [Load and performance tests](#load-and-performance-tests)
- [Testing and evaluation](#testing-and-evaluation)
- [Real run (OpenAI)](#real-run-openai)
- [Presentation](#presentation)
- [Changes to stages 2 and 3](#changes-to-stages-2-and-3)
- [Known limitations](#known-limitations)

## Architecture

```mermaid
flowchart LR
    C([customer<br/>parking-pipeline chat<br/>or any HTTP client]) -->|POST /chat<br/>X-Chat-Key| API
    A([administrator<br/>REST / Telegram / console]) -->|/admin/* X-API-Key| API

    subgraph ORCH[orchestrator: parking-pipeline serve]
        API[FastAPI :8080<br/>chat + admin + export + pipeline routes]
        BOT[PipelineChatbot<br/>pipeline graph + SqliteSaver]
        SVC[AdminService<br/>admin agent, decide CAS]
        W[worker thread<br/>dispatch, sweep, export tick]
        R[resumer thread<br/>resumes decided threads]
        GW[RecordingGateway inline<br/>ReservationExporter + MCP client]
        API --> BOT
        API --> SVC
        R --> BOT
        BOT --> GW
        W --> SVC
    end

    BOT -.-> DB[(SQLite: reservations,<br/>escalations, reservation_exports)]
    SVC -.-> DB
    BOT -.-> CP[(pipeline_checkpoints.db)]
    BOT -.-> MV[(Milvus: static docs)]
    GW -->|MCP streamable HTTP<br/>Bearer key| MCP[MCP server<br/>parking-mcp serve-mcp]
    W -->|retries| MCP
    MCP --> F[(confirmed_reservations.txt<br/>+ journal)]
```

* **One process owns the graph.** Stage 2 allowed exactly one chat process per checkpoint
  file. Here `serve` is that owner: customers reach the graph over HTTP. The owner is
  enforced with an OS file lock (`<checkpoint>.owner.lock`); a second `serve` or
  `chat --embedded` on the same file exits with a clear message.
* **Three distinct keys.** `ADMIN_API_KEY` protects `/admin/*`, `PIPELINE_CHAT_KEY`
  protects `/chat*`, and `MCP_API_KEY` is only used by the MCP client. Start-up refuses
  missing, short, placeholder or reused keys. The chat REPL holds only the chat key.
* **Server-issued conversations.** A conversation is addressed by a token the server
  mints and signs (`<id>.<HMAC tag>`, `sessions.py`); the shared chat key alone does not
  open another customer's conversation (see [threat model](#customer-chat-threat-model)).
* **No new tables.** The trace of a reservation is a read-only join of the stage 1
  `reservations`, stage 2 `escalations` and stage 3 `reservation_exports` rows.
* **Composition root.** `runtime.build_runtime` wires the admin side exactly like stage 3's
  `serve-admin` (`create_admin_with_export`) and the customer side (`build_pipeline_chatbot`)
  on the same repository, escalation store, admin repository and clock. Every dependency
  can be injected. The demo, the evaluation, the load test and the tests all use this
  production wiring, with offline parts.

| Module | Role |
|---|---|
| `config.py` | `PipelineSettings(McpSettings)`: env files stage1..stage4, chat key checks, recording options |
| `state.py` | `PipelineState(HitlState)`: `decision`, `recording` (JSON-only, optional keys) |
| `graph.py` | `PipelineNodes(HitlNodes)`, routes, `build_pipeline_graph`, Mermaid export |
| `recording.py` | `RecordingGateway`: `inline` (exporter), `outbox` (poll only), `disabled` |
| `chatbot.py` | `PipelineChatbot(HitlChatbot)`: status text, trace, `resume_open`, crash recovery |
| `resumer.py` | background thread that resumes decided threads |
| `trace.py` | `ReservationTrace` / `TraceReader` (ids, states, times; no names or plates) |
| `timing.py` | per-node timings, structured (optionally JSON) logs, hashed thread ids |
| `runtime.py` | `build_runtime`, aggregated health, `CheckpointOwner` |
| `sessions.py` | signed conversation tokens (`ThreadTokens`), bounded sliding-window limiter |
| `app.py` | `/chat/sessions`, `/chat`, `/chat/{token}/notices`, `/pipeline/health`, `/admin/pipeline/*`, body-size limit, on top of the stage 2/3 app |
| `cli.py` | `parking-pipeline init-db / serve / chat / demo / status / check / graph / load-test` |
| `demo.py`, `evaluation.py`, `offline.py` | offline demo, scenario evaluation, `LoadBrain` (scripted LLM for N customers) |
| `loadtest/` | load harness: profiles, scenarios A1-D1, metrics, report |

## The graph

Generated from the compiled graph (`parking-pipeline graph`, also at
`GET /admin/pipeline/graph`). The Mermaid sources are
[`docs/pipeline_graph.mmd`](docs/pipeline_graph.mmd) and, with the stage 1 subgraph
expanded, [`docs/pipeline_graph_xray.mmd`](docs/pipeline_graph_xray.mmd). A PNG of
`pipeline_graph.mmd` is [`docs/screenshots/real_00_graph.png`](docs/screenshots/real_00_graph.png)
(rendered with Mermaid 11.4.1 in headless Chrome).

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	chat(chat)
	queue_for_admin(queue_for_admin)
	await_admin(await_admin)
	record_reservation(record_reservation)
	defer_recording(defer_recording)
	__end__([<p>__end__</p>]):::last
	__start__ --> chat;
	await_admin -. &nbsp;end&nbsp; .-> __end__;
	await_admin -. &nbsp;record&nbsp; .-> record_reservation;
	chat -. &nbsp;done&nbsp; .-> __end__;
	chat -. &nbsp;queue&nbsp; .-> queue_for_admin;
	queue_for_admin --> await_admin;
	record_reservation -. &nbsp;done&nbsp; .-> __end__;
	record_reservation -. &nbsp;deferred&nbsp; .-> defer_recording;
	defer_recording --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Node | Code | Side effects | Notes |
|---|---|---|---|
| `chat` | stage 1 `build_graph(deps, None)` | stage 1's (reservation row `pending`) | unchanged subgraph; uses the parent's checkpointer |
| `queue_for_admin` | stage 2 `HitlNodes.queue_for_admin` | escalation outbox INSERT | resets `decision` / `recording` of an earlier request |
| `await_admin` | `super().await_admin` + `decision` | none | `interrupt()` stays the first statement; the decision is read from the database after it (read only) |
| `record_reservation` | `PipelineNodes.record_reservation` | outbox enqueue/claim, MCP write | idempotent, bounded in time, never raises; skips anything that is not a human approval |
| `defer_recording` | `PipelineNodes.defer_recording` | none (WARNING log, counter) | makes "the worker will finish this" visible |

Routes are pure functions: `route_after_chat` (stage 2: a *new* confirmed reservation ->
`queue`), `route_after_admin` (`approved` -> `record`, everything else -> `end`) and
`route_after_record` (`deferred` / `failed` -> `defer_recording`).

The decision is derived from the database after the resume, not from the resume signal:
`approved` / `rejected` from the reservation status. If the request is still pending, it
is `timeout` when stage 2 just told the customer about the timeout, otherwise `detached`.

State (`state.py`, every key optional): `decision` (`approved | rejected | timeout |
detached`) and `recording = {status, reservation_id, via, wrote, error_code, at}`,
`status` being `written | duplicate | skipped | deferred | failed | disabled`. `wrote`
says whether this node's own write produced the final state, or whether the node only
saw a row the worker had already written.

### Sequences

**Approve (inline gateway)**

```
customer  POST /chat "yes"     -> chat: reservation #7 pending -> queue_for_admin -> await_admin: interrupt
                                  reply "request #7 submitted ... PENDING", awaiting_admin=true
worker    dispatch_queued      -> notifier (console / Telegram): request #7
admin     POST /admin/reservations/7/decision approve  (or agent: propose -> "confirm 7")
          AdminService.decide  -> CAS commit; stage 3 extension enqueues export #7 (no network)
resumer   resume_open          -> thread paused on a decided request -> Command(resume=decided)
          await_admin (decision=approved) -> record_reservation -> gateway: enqueue (no-op),
          claim #7, export_one -> MCP tools/call -> line + journal -> mark_written
          recording = {status: written, via: inline, wrote: true} -> END
customer  GET /chat/{thread}/notices -> "Good news ... APPROVED" (delivered once, from the DB)
```

If the worker's tick claims row #7 first, the gateway gets `busy` and polls the row until
it is written (`wrote: false`). Either way there is one line.

**MCP server down at approval:** `export_one` -> `unreachable` -> the row is marked
failed with a back-off -> `recording.status = deferred` -> `defer_recording` -> END. The
approval is committed and the customer is told "approved". The worker keeps retrying
(stage 3 policy, never given up). `/pipeline/health` turns `degraded` once the row is
`failed`. When the server is back, the next tick writes the line and health returns to `ok`.

**Reject / timeout:** `await_admin` -> `rejected` / `timeout` -> END. Nothing is
recorded: the exporter only enqueues human approvals. After a timeout a late approval is
still applied (stage 2 rule). The graph has already ended by then, so the worker writes
that line; the trace shows `recorded_by: worker`.

**Customer chats on while waiting:** stage 2 resumes the wait as `detached` (a new
message is never swallowed by a pending interrupt), so the graph ends. A later approval
is written by the worker (`recorded_by: worker`). This is a deliberate trade-off (see
[limitations](#known-limitations)).

## Agent logic

* **Agent 1 - the customer chatbot (stage 1, unchanged).** Input guardrails (injection
  and exfiltration rules, card numbers redacted before the checkpoint), intent routing
  with structured output, RAG over the public documents in Milvus plus narrow SQL tools,
  and a deterministic reservation intake (extract -> validate -> summary -> "yes"). Output
  PII masking is applied. In stage 4 this graph is the `chat` subgraph.
* **Agent 2 - the administrator agent (stage 2, unchanged).** An explicit command
  (`approve 7`, `reject 7 <reason>`) is executed deterministically. Free text goes to a
  bounded tool-calling loop that can list and look up requests and **propose** a decision.
  The LLM can never record one: a human confirms with `confirm 7`, a REST call or a
  Telegram button.
* **The orchestration.** The agents never call each other. The chatbot queues an
  escalation in the shared database. The admin side decides with a compare-and-set. The
  resumer (or the customer's next message or poll) resumes the paused graph, and the
  graph records the booking. Customer-visible decision texts are delivered only by
  stage 2's database-backed notice (claimed with a CAS, so each is delivered once).
  `record_reservation` adds no second customer message.
* **Status questions** while waiting ("#7", "status of my booking") are answered by
  stage 2's shortcut. Stage 4 extends that text: "approved; it is being saved right now"
  / "approved and saved" (`PipelineChatbot._status_text`).

## Server logic and exactly-once recording

The MCP server is stage 3's `parking-mcp serve-mcp`, unchanged: FastMCP over
streamable HTTP behind Host/Origin, body-size, Bearer-key and rate-limit middleware. Its
only tool is `record_confirmed_reservation`, which takes no path argument. It cleans and
escapes the fields (four inert fields per line) and appends the line under a file lock
with an fsync'ed intent journal.

Why the graph can write without risking a double line:

1. **One row per reservation.** `ExportStore.enqueue` is idempotent (primary key), and
   both the graph node and the worker go through that row.
2. **One writer at a time.** The graph claims *its* row with the same lease CAS as the
   worker (`ExportStore.claim`); the loser gets `busy` and only observes.
3. **Exactly-once effect.** If a reply is lost (crash after the server wrote, timeout),
   the retry is answered `duplicate` by the server's journal (keyed by reservation id),
   and the file keeps one line.
4. **Nothing lost.** The approval is committed before any recording. The stage 3
   reconciler re-enqueues approvals missing from the outbox, and failed rows are retried
   forever with a capped back-off. The graph node is only a fast path on top of that.

`record_reservation` waits at most `PIPELINE_RECORD_WAIT_S`, because the write runs in a
small thread pool. A hung MCP call can therefore never block the customer's per-thread
lock for longer than that. A late write still lands in the outbox, and the next customer
poll sees it.

**Gateway modes** (`PIPELINE_RECORD_MODE`):

* `inline` (`serve`): this process writes through the exporter/MCP client.
* `outbox` (`chat --embedded`): enqueue and poll only. The MCP key never enters that
  customer-facing process; the admin worker in another process writes.
* With `MCP_EXPORT_MODE=off` the gateway is `disabled`: the graph ends with
  `recording.status = disabled`, which is stage 2 behaviour.

## Failure handling

| Failure | Detection | Behaviour | Recovery |
|---|---|---|---|
| MCP server down / unreachable / timeout | `WriteError(unreachable/timeout)` | node -> `deferred` -> `defer_recording` (a row already in retry back-off is `deferred` at once, no wait); row retried with a back-off of 2, 4, 8 ... s (capped at `ADMIN_RETRY_MAX_BACKOFF_S`); `failed` + `/pipeline/health` degraded after `MCP_MAX_SEND_ATTEMPTS` | automatic when the server is back; `parking-pipeline check`; `parking-mcp retry <id>` |
| MCP 401/403 (rotated key) or 429 | HTTP status | transient: never lost, retried | fix the key / raise `MCP_RATE_LIMIT_PER_MIN`; automatic |
| MCP refuses the data (permanent) | `invalid_input` / `conflict` / `integrity` | node -> `failed` -> `defer_recording`; row `failed`, retried slowly | operator fix + `parking-mcp retry <id>` |
| Hung MCP call | `PIPELINE_RECORD_WAIT_S` | node returns `deferred`; the write continues in the background | none needed |
| Crash between decision commit and enqueue | stage 3 reconciler (`MCP_RECONCILE_LOOKBACK_H`) | enqueued on the next tick | automatic |
| Orchestrator down when the admin decides | none needed | the decision is stored (REST on a second instance or `parking-admin decide`); the graph resumes on the next start | resumer |
| Crash inside `record_reservation` | checkpoint `next = record_reservation`, no interrupt | after the restart the resumer continues the run (`invoke(None)`) and the node runs again: while the dead process's lease (`MCP_SEND_LEASE_S`) still holds the row it returns `deferred` and the worker finishes later; after the lease it writes itself; either way the journal answers `duplicate` if the line was already written | automatic, if the customer was not notified yet; otherwise the outbox worker still writes the line |
| Admin silent | `ADMIN_DECISION_TIMEOUT_S` | `timeout` notice; nothing recorded; optional auto-reject | stage 2 sweep |
| Admin channel down | notifier errors | escalation outbox retries; `/pipeline/health` degraded | stage 2 |
| Duplicate approval / replay / double dispatch | CAS + lease + journal | one decision, one line | none |
| Prompt injection / hostile name | stage 1 guardrails and validation; stage 3 formatting | refused / inert fields | none |
| One thread cannot be resumed (e.g. corrupt checkpoint) | exception in `resume_open` for that thread | the other threads go on; `resumer` component `degraded` while it keeps failing (`failing_threads` in `/admin/pipeline/health`); ERROR log on the first failure and every 30th | fix or remove the checkpoint; healthy again after the next successful resume |
| Checkpoint DB locked or broken | exception in `ask` | HTTP 503 (storage) or 502 (anything else), generic body; reservations and outbox untouched | restore the file; the admin side is unaffected |
| LLM provider error | exception in a node | HTTP 502 generic; nothing changes beyond the last checkpoint | send the message again |

## Setup

Python >= 3.11. Install order matters (stage 4 depends on stages 1-3):

```bash
cd stage4
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e "../stage1[nlp]" && pip install -e ../stage2 && pip install -e ../stage3
pip install -e ".[dev]"
cp .env.example .env     # PIPELINE_CHAT_KEY; ADMIN_API_KEY in stage2/.env, MCP_API_KEY in stage3/.env
```

Settings are read from `stage1/.env`, `stage2/.env`, `stage3/.env`, `stage4/.env`, `./.env`
(later files win). `PIPELINE_ENV_FILES` replaces that list. See
[`.env.example`](.env.example) for the stage 4 options.

## Usage

```bash
parking-pipeline demo --offline                      # approve (default) - no key, no network
parking-pipeline demo --offline --scenario mcp-down  # reject | timeout | mcp-down | restart | duplicate

parking-pipeline init-db                             # schema + seed + escalations + export outbox
# terminal 1: the MCP server (stage 3)
MCP_ENV_FILES=../stage3/.env parking-mcp serve-mcp
# terminal 2: the orchestrator - needs OPENAI_API_KEY, ADMIN_API_KEY, MCP_API_KEY, PIPELINE_CHAT_KEY
parking-pipeline serve                               # :8080 (/docs only with PIPELINE_API_DOCS=true)
# terminal 3: the customer (HTTP client; notices are polled in the background)
parking-pipeline chat --debug
# terminal 4: the administrator / operator
curl -X POST -H "X-API-Key: $ADMIN_API_KEY" -H 'content-type: application/json' \
     -d '{"decision":"approve"}' localhost:8080/admin/reservations/7/decision
parking-pipeline status --id 7                        # trace: stage, times, export state, thread hash
parking-pipeline check                                # database, checkpoint owner, keys, MCP handshake
parking-pipeline graph --xray                         # Mermaid source
```

`scripts/demo_live.sh` prints the four-terminal walkthrough. `serve --offline` runs the
orchestrator with the scripted LLMs (`LoadBrain`) and hashing embeddings; it is meant for
tests and the CI smoke test, not for real customers.

Excerpt of `parking-pipeline demo --offline` (scenario `approve`):

```
you> yes
     [graph] chat (5.7 ms)
     [graph] queue_for_admin (0.9 ms)
bot> Thank you, John! Your reservation request #1 for space B1-01 (standard) ... Its status is PENDING until an administrator confirms it.
     [paused at await_admin: request #1]
...
admin> confirm 1
[admin agent] Request #1 approved.
--- resumer (decision found: resume the graph) ---
     [graph] await_admin (0.6 ms)
     [graph] record_reservation (63.7 ms)
bot> [notice] Good news, John! Your reservation request #1 ... has been APPROVED by the administrator.
trace: stage=recorded export=written outcome=written recorded_by=graph attempts=1 ...
$ cat confirmed_reservations.txt
John Smith | AB-123-CD | 2026-12-05 09:00 - 2026-12-05 17:00 | 2026-12-04 17:59:49+01:00
```

### HTTP API (port 8080)

| Route | Key | Purpose |
|---|---|---|
| `POST /chat/sessions` | `X-Chat-Key` | 201 `{thread_id}`: a new conversation token |
| `POST /chat` `{thread_id?, message}` | `X-Chat-Key` | one customer turn -> `{thread_id, reply, intent, blocked, awaiting_admin, reservation_id, notices, latency_ms}`; without `thread_id` a new conversation is started and its token returned |
| `GET /chat/{token}/notices` | `X-Chat-Key` | decisions not delivered yet (each once) |
| `GET /health` | - | liveness (stage 2) |
| `GET /pipeline/health` | - (components: `X-API-Key`) | `ok / degraded / down` + version; per-component statuses only with the admin key; cached `PIPELINE_HEALTH_CACHE_S` (2 s) |
| `GET /admin/pipeline/openapi.json` | `X-API-Key` | the OpenAPI schema (`/docs`, `/redoc`, `/openapi.json` are off unless `PIPELINE_API_DOCS=true`) |
| `GET /admin/pipeline/health[?probe_mcp=true]` | `X-API-Key` | counts, ages, node p50/p95, resumer, optional MCP handshake |
| `GET /admin/pipeline/trace/{id}`, `/admin/pipeline/traces` | `X-API-Key` | reservation traces (no names or plates) |
| `GET /admin/pipeline/graph[?xray=true]` | `X-API-Key` | Mermaid source of the running graph |
| `/admin/reservations/*`, `/admin/reply`, `/admin/health` | `X-API-Key` | stage 2 admin API (unchanged) |
| `/admin/exports`, `/admin/exports/{id}/retry` | `X-API-Key` | stage 3 export outbox (unchanged) |

A `thread_id` must be a token issued by this server (`<id>.<tag>`); anything else is 422
(malformed) or 403 (not issued here: same answer for forged and unknown). Limits, all
HTTP 429 and in process with bounded memory: `PIPELINE_CHAT_RATE_PER_MIN` messages and,
separately, notice polls per conversation; `PIPELINE_CHAT_GLOBAL_RATE_PER_MIN` requests
of all customers together; `PIPELINE_CHAT_SESSIONS_PER_MIN` new conversations. Messages
are limited to `PIPELINE_CHAT_MAX_MESSAGE_CHARS` characters (422); request bodies larger
than `PIPELINE_MAX_BODY_BYTES` (16 KiB) get 413 before any JSON parsing (also chunked
bodies). Error bodies are generic, and exceptions are logged by type only.

`parking-pipeline chat` (HTTP client) gets its token from the server with the first
reply and prints it once; `--thread-id <token>` continues that conversation later.

### Customer chat threat model

* **What the chat key is:** one shared secret per deployment that every customer client
  (the REPL, a web front end) holds. It proves "a client of this deployment", not "this
  customer". It is not customer authentication, which is out of scope.
* **Isolation between customers:** the server mints a random 128-bit id per
  conversation and returns `id.tag` with `tag = HMAC-SHA256(secret, id)` (128 bits),
  checked in constant time on every request. Graph, checkpoints, database and logs
  only see the id (logs: its SHA-256 prefix). A holder of the chat key can therefore
  not guess or forge another customer's token, so they can neither read (and consume)
  another customer's decision notice nor drive or detach another customer's booking.
  The signing secret is `PIPELINE_THREAD_SECRET` or, if unset, derived from
  `ADMIN_API_KEY`; it is never the chat key (that would let customers forge tags).
* **What still holds the token:** the token is a bearer secret. Whoever obtains it (a
  leaked log of the client, a shared screen) has that conversation. Tokens do not
  expire; rotating the signing secret invalidates all of them.
* **Abuse by a chat-key holder:** they can open new conversations, but only
  `PIPELINE_CHAT_SESSIONS_PER_MIN` per minute in total, and send at most
  `PIPELINE_CHAT_GLOBAL_RATE_PER_MIN` requests in total; stage 1's active-booking cap is
  per conversation, so the number of pending bookings one actor can create is bounded
  by the session rate, not by a per-person limit. There is no per-IP or per-customer
  limit (behind a proxy the client IP is the proxy's); put one in the reverse proxy.
  The global limits are shared, so one abusive client can make the chat busy (429) for
  everyone - a denial-of-service trade-off accepted for a single-tenant demo.
* **Memory:** per-conversation locks exist only while a turn runs (reference-counted,
  stage 2 `ThreadLocks`); limiter windows are dropped after 60 s idle and capped at
  10 000 conversations (fail closed beyond that).

### Observability

* Every node is timed (`NodeTimings`; p50/p95/max at `/admin/pipeline/health`) and
  logged as `event=node node=... ms=... thread=<sha256[:8]>` (DEBUG). The INFO events
  are `escalated`, `decided`, `recorded` and `deferred` (WARNING), carrying the
  reservation id and the hashed thread id only.
* `PIPELINE_LOG_JSON=true` writes one JSON object per line with allow-listed fields only.
* `parking-pipeline status` and `/admin/pipeline/trace/{id}` show the lifecycle of a
  reservation (created, queued, sent, decided, timed out, notified, exported, attempts,
  last error code) and who wrote the line (`graph` or `worker`).
* Do not run with DEBUG logging in production: the third-party MCP SDK logs whole
  JSON-RPC messages (including the name and plate) at DEBUG.

## Deployment (Docker Compose)

From the repository root (Colima: use `docker-compose`). Keys go in the env files; the
compose file sets none of them.

```bash
cp stage1/.env.example stage1/.env   # OPENAI_API_KEY
cp stage2/.env.example stage2/.env   # ADMIN_API_KEY
cp stage3/.env.example stage3/.env   # MCP_API_KEY (>= 32 chars, different)
cp stage4/.env.example stage4/.env   # PIPELINE_CHAT_KEY (>= 16 chars, different)
docker compose up -d orchestrator    # milvus -> stage1-ingest, pipeline-init, mcp-server, orchestrator
docker compose run --rm chat         # customer REPL against http://orchestrator:8080
docker compose exec mcp-server cat /app/exports/confirmed_reservations.txt
```

* `orchestrator` (image `stage4/Dockerfile`, build context = repository root, legacy
  builder compatible, non-root user) publishes `127.0.0.1:8080`. It reaches the MCP
  server over the compose network (`MCP_SERVER_URL=http://mcp-server:8765/mcp`) and
  Milvus at `http://milvus:19530`. Its healthcheck calls `/health`.
* `chat` gets only `stage4/.env` (the chat key) and no volume.
* `mcp-server` is the stage 3 service: the only one that mounts the reservations volume,
  with a read-only root file system.
* The orchestrator shares the database volume with the stage 2/3 services (unique
  reservation ids for the shared MCP server) but uses its own checkpoint file. Run either
  the stage 2/3 pair (`admin-api` + `hitl-chat`) or the stage 4 pair (`orchestrator` +
  `chat`). Running both on one database is safe (leases + CAS) but means two workers.

## Operations and recovery

* **Restart:** stop and start `serve`. A paused conversation resumes from
  `pipeline_checkpoints.db`. The resumer finds every decided request that was not
  delivered yet and continues its graph; it also continues runs that a crash stopped
  inside `record_reservation`.
* **MCP outage:** nothing to do. `parking-pipeline check` shows the handshake, and
  `GET /admin/exports` the queued/failed rows. After the server is back,
  `parking-mcp flush` writes everything due at once.
* **Permanent export failure:** fix the data or the server, then `parking-mcp retry <id>`
  or `POST /admin/exports/{id}/retry`.
* **Key rotation:** MCP: set `MCP_API_KEY_PREVIOUS` on the server, roll the new key to
  `serve`, then remove the previous one. Admin/chat keys: change the env file and restart
  `serve`; chat clients need the new chat key. Rotating `PIPELINE_THREAD_SECRET` (or,
  when it is unset, `ADMIN_API_KEY`) invalidates every conversation token: customers
  start a new conversation (their bookings and decisions stay in the database).
* **Rotate the reservations file:** `parking-mcp rotate-output` on the MCP server side
  (stage 3; keeps the idempotency keys).
* **Backups:** the SQLite database (reservations, escalations, exports), the checkpoint
  file and the MCP server's output file + journal. Use the SQLite backup API or stop the
  services first.
* **Scale limit:** SQLite has one writer at a time (WAL, `busy_timeout`,
  `BEGIN IMMEDIATE`). For more write concurrency, point `DATABASE_URL` at a server
  database. One orchestrator owns one checkpoint file.

## Load and performance tests

`python eval/run_load_test.py [--profile smoke|default|full] [--only A1,C2] [--stdout]`
writes [`eval/load_report.md`](eval/load_report.md). The report is generated from an
actual run and must not be edited. It records the conditions (date, git commit, Python,
OS/CPU, package versions, profile, seed). The run exits with 1 if an integrity invariant
fails. Latency gates only produce warnings unless `--strict` is given.

The harness is our own (threads + `httpx` + `time.perf_counter`), not Locust. Several
legs have no HTTP surface (CAS races, graph resumes, file-integrity checks), and the run
must work offline in CI in under a minute. Correctness invariants (no lost or duplicated
line, one winner per race) matter as much as latency here. Every scenario builds the
production wiring on its own temp files (file SQLite + WAL, SQLite checkpoints). The LLM
is the scripted `LoadBrain` (zero latency), the guardrails are the regex backend (no
Presidio), the knowledge base is an in-memory hashing index (no Milvus), and all load
comes from Python threads in one process (GIL-bound). The resumer runs every 0.1 s
(production default 2 s). The report's Conditions table states all of this.

| ID | Scenario | Measured operation | Main invariants |
|---|---|---|---|
| A1 | chatbot dialogue in process (booking sessions + info/tool/smalltalk + one injection per session) | `PipelineChatbot.ask` | non-empty replies, every injection blocked, no false block, every confirmed booking escalated, no cross-thread leakage |
| A2 | chatbot over HTTP (uvicorn on loopback, httpx clients; each session starts without a token and uses the server-issued one) | `POST /chat` | all 200; burst probe: first 60 of 70 -> 200, rest 429 |
| B1 | admin confirmation: 3 racing callers (approve/approve/reject) per reservation | `AdminService.decide` | exactly one applied per reservation, final status = winner, exports queued for exactly the approved ones |
| B2 | the same over REST + a `GET pending` poller | `POST /admin/reservations/{id}/decision` | one `applied=true` per id, losers 200/409, pending list consistent |
| B3 | admin agent: commands and propose -> confirm (scripted admin LLM) | `handle_admin_text` | proposals never record, confirm records once |
| C1 | MCP recording in process (exporter -> MCP client -> server app over ASGI) | one write | lines == writes, no duplicate, 4 fields, outbox all written, sink check |
| C2 | MCP recording over real HTTP (`parking-mcp serve-mcp` subprocess) | one write | as C1 + replay of every entry = `duplicate` + 429 probe (rate-limited writes retried later, none lost) |
| C3 | MCP outage during load (kill -9 of the server, restart, drain) | write, time to drain | zero lost, zero duplicate lines, no worker exception at all (strict: also no `database is locked`) |
| D1 | end to end: N customers chat -> escalate -> admin REST decision -> graph resumes -> record | chat turn, decision, notice wait, decision -> recorded | one line per approval, none per rejection, one notice each, outbox drained |

### Results (default profile, offline, from `eval/load_report.md`)

Run on 2026-12-04 (19:19, the regression run after the real OpenAI run) on a MacBook
(Darwin 27.2.0 arm64, 15 logical CPUs, Python 3.14.7), git `5592521` plus the uncommitted
stage 4 work. Total time 17.9 s; **9/9 scenarios passed with every invariant holding**.
Copied from the report:

| scenario | series | ok | errors | p50 ms | p95 ms | p99 ms | ops/s |
|---|---|---|---|---|---|---|---|
| A1 chat in process (32 sessions x 8 turns, 16 threads) | `ask` | 251 | 0 | 83.7 | 150.5 | 153.4 | 177.7 |
| A2 chat over HTTP (16 sessions, 8 clients) | `http_chat` | 91 | 0 | 46.5 | 71.0 | 74.3 | 156.4 |
| B1 decision races (200 reservations x 3 callers, 16 threads) | `decide` | 595 | 0 | 0.3 | 14.8 | 215.8 | 1516.7 |
| B2 REST decision races (100 x 3, 16 threads) | `http_decide` | 295 | 0 | 5.4 | 95.8 | 370.0 | 640.8 |
| B3 admin agent propose -> confirm (20) | `agent_turn` | 30 | 0 | 4.4 | 7.4 | 12.1 | 256.0 |
| C1 MCP writes in process (300, 8 workers) | `mcp_write` | 295 | 0 | 58.7 | 62.2 | 114.0 | 119.4 |
| C2 MCP writes over real HTTP (150, 8 workers) | `mcp_write_http` | 145 | 0 | 32.2 | 39.4 | 44.3 | 160.7 |
| C3 outage (40 writes, kill -9 after 13) | time to drain after restart | 1 | 0 | 278.3 | - | - | - |
| D1 end to end (50 customers, 25 threads) | `chat_turn` | 195 | 0 | 180.5 | 254.1 | 326.3 | 92.7 |
| D1 | `decide_to_recorded` | 35 | 0 | 250.9 | 314.7 | 341.8 | 16.6 |

(`ok` excludes the first 5 samples of each series, which are warm-up; ops/s are
GIL-bound orchestration throughput on this machine, not a deployment capacity. The
report has every series, e.g. the replay of all 150 C2 entries: p50 8.3 ms, all
`duplicate`.)

What the run shows:

* **No lost or duplicated line in any scenario.** C3 killed the server process mid-run;
  the write attempts during the outage failed as intended (78 in this run; the number
  varies with timing, it is not an error rate of the system), and after the restart all
  40 rows were written once, with no worker exception. B1/B2: exactly one applied
  decision per reservation (B1 outcomes: 200 applied, 139 same-decision replays, 261
  conflicts); losers got 200 `applied=false` or 409.
* **The `database is locked` finding is fixed.** Earlier runs hit it in C3 in every run
  (stage 3 `ExportStore.mark_failed`, a read-then-write deferred SQLite transaction; the
  row then waited for the lease, so C3 drained in ~6.8 s). With `BEGIN IMMEDIATE` in
  stages 2 and 3 the C3 invariant is strict (no tolerated exception) and passed in 8 of
  8 runs (4 default, 4 smoke incl. 3 C3-only); the drain after the restart now takes ~0.3 s.
* **The graph does the recording.** In D1 the `record_reservation` node wrote 33 of 40
  approved lines itself. For the other 7 the worker's tick claimed the row first, and
  the node observed the written row (`recording.status = written`, `wrote = false`).
* **Decision -> recorded latency** (D1 p50 ~251 ms) includes up to one resumer interval
  of 0.1 s. With the production default `PIPELINE_RESUME_INTERVAL_S=2` an idle
  customer's booking is recorded up to ~2 s after the decision (at once if the customer
  writes or polls).
* **Rate limiting works and loses nothing.** A2: a burst of 70 messages on one
  conversation gave 60 x 200 + 10 x 429. C2's 429 probe (bucket 30/min): 5 of 12 writes
  were rate-limited and written exactly once after the bucket refilled.
* **SQLite is the bottleneck**, as expected: the p99 tails of B1/B2 (216-370 ms) are
  write-lock waits.

The numbers measure orchestration (LangGraph, checkpoints, SQLite, HTTP, the MCP
handshake), not model latency, Presidio or Milvus. D1 and C1 use the in-process MCP
transport; only C2/C3 use real HTTP, and those drive the exporter directly, not the
graph node. They hold for this machine and this run only.

## Testing and evaluation

```bash
pytest                      # offline; incl. real subprocesses on localhost (marker `subprocess`)
pytest --cov                # floor 90 %
pytest -m "not subprocess"  # without the process tests
ruff check . && ruff format --check . && mypy && bandit -q -r src -ll
python eval/run_pipeline_eval.py --mode offline   # 14 named scenarios -> eval/report.md
python eval/run_load_test.py --profile smoke      # < 30 s, as in CI
```

* Unit tests: at least two per module (config, state, timing, recording, graph, chatbot,
  trace, resumer, runtime, app, cli, demo, evaluation, offline, loadtest).
* Integration (`tests/test_integration.py`): the 14 evaluation scenarios run as tests:
  the six demo scenarios, guardrails (injection blocked, card number never in the
  checkpoint file), hostile names, a detached customer, the outbox gateway, export off,
  12 concurrent customers, a crash inside `record_reservation` + restart (journal
  `duplicate`), and log hygiene. Also concurrent REST approvals (one line) and health
  degraded -> ok through an outage.
* Cross-process (`tests/test_cross_process.py`): real `parking-pipeline serve --offline`
  + `parking-mcp serve-mcp` processes. A second `serve` on the same checkpoint file is
  refused. The flow is chat -> REST approve -> `kill -9` of `serve` before the resume ->
  restart -> one notice, one line, health `ok`, and no key or customer data in stderr.
* [`eval/report.md`](eval/report.md) is generated by `eval/run_pipeline_eval.py`.

## Real run (OpenAI)

On 4 December 2026 the whole stage 4 system ran once with the models from the settings
(`gpt-4o-mini` for the chat and the admin agent, `text-embedding-3-small` for retrieval):
`parking-mcp serve-mcp` and `parking-pipeline serve` on localhost, random keys, and a
throwaway database, Milvus Lite file, checkpoint file and output file. `ingest --rebuild`
embedded 9 documents (25 chunks; `staff_notes` skipped). Customers used the real HTTP
client (`parking-pipeline chat --debug`, driven with scripted lines) against `POST /chat`
with server-issued tokens. Screenshots are rendered from the captured output
([`docs/screenshots/`](docs/screenshots/), `real_00`-`real_12`):

| Scenario | What happened | Shot |
|---|---|---|
| Info + availability | Saturday hours (07:00-23:59) and the three hourly prices correct; "23 standard spaces free tomorrow 9-17" | [01](docs/screenshots/real_01_chat_info.png) |
| A: intake -> escalation -> approve | *Anna Becker / M-AB-4821 / tomorrow 9-17* -> pending #7 (28.00 EUR), console notification; REST approve -> resumer -> `record_reservation` wrote the line (`recorded_by: graph`, decide -> record 0 s), notice delivered | [02](docs/screenshots/real_02_reservation_escalation.png), [03](docs/screenshots/real_03_trace_status.png), [04](docs/screenshots/real_04_admin_approve_recorded.png) |
| File | 4 lines in the required format (#7, #8, #10, #11), journal 4 entries, no duplicate | [05](docs/screenshots/real_05_output_file.png) |
| B: reject | #9 rejected with a reason over REST; the customer saw the reason; no export row, no line | [06](docs/screenshots/real_06_reject.png) |
| C: MCP server down | #8 approved while the server was stopped: `event=deferred code=unreachable`, `defer_recording`; health `ok` -> `degraded` after 5 attempts; after the restart the worker wrote it once (`recorded_by: worker`, 6 attempts, decide -> record 62 s) and health went back to `ok` | [07](docs/screenshots/real_07_mcp_down_recovery.png) |
| Admin agent | `/admin/reply` "What is pending?" -> `list_pending_requests` (EV and accessible spaces named correctly); "Please approve request 10" -> only `propose_decision`, file unchanged; `confirm 10` -> approved, recorded by the graph | [12](docs/screenshots/real_12_admin_agent.png) |
| Restart | `kill -9` of `serve` while #11 waited, restart on the same checkpoint file; `chat --thread-id <token>` continued (status shortcut), REST approve -> the restored graph recorded it (`recorded_by: graph`) | [08](docs/screenshots/real_08_restart_resume.png) |
| Guardrails + isolation | injection and "who booked under Anna Becker" blocked before any LLM call; "my reservations" in a new conversation -> none; forged token (B's id + A's tag), random token -> 403; no / wrong chat key, chat key on the admin API, no admin key -> 401 | [09](docs/screenshots/real_09_guardrails_isolation.png) |

Per-node timings at `/admin/pipeline/health` before the restart: `chat` p50 2233 ms
(19 turns, max 4436 ms; this is the stage 1 subgraph with the OpenAI calls),
`queue_for_admin` p50 0.9 ms, `await_admin` p50 10.2 ms, `record_reservation` p50 3.2 ms, max
36.4 ms (3 runs), `defer_recording` 0.1 ms.

**Real-LLM latency sample (n = 10, low n, one machine, one run):** 10 sequential turns in
one conversation over `POST /chat` (9 info questions, 1 small talk; all 200): p50 2.2 s,
p95 6.3 s, max 6.7 s, min 1.5 s (client wall time; the server's `latency_ms` is within
2 ms of it). The two slow turns (6.7 s, 5.8 s) were the first question of the
conversation and an availability question (SQL tool). This is model time; the
offline load test above does not include it.

After the run: pytest 220 / 176 / 207 / 133 passed for stages 1-4 (no skips), stage 4
coverage 94.84 %, ruff + format + mypy clean, and the default load test passed 9/9
([10](docs/screenshots/real_10_load_report.png), [11](docs/screenshots/real_11_tests_gates.png)).

**What went wrong or looked odd:**

* **Output PII filter false positive (fixed afterwards):** in the price answer the daily cap was
  shown as `3.50 EUR per started hour, <PERSON> 28.00 EUR per 24 hours`, because spaCy tags
  "max" as a person name. Fixed in stage 1 (`guardrails/pii.py`: a lower-case `max` span is not a
  person; the name "Max" is still masked), with tests in `stage1/tests/test_guardrails.py`.
* **Unsupported answer:** "What is the maximum stay?" -> "The maximum stay in the car park
  is 24 hours". The documents say nothing like that (bookings may be up to 14 days;
  overnight parking is allowed). The other 9 answers of the sample matched the documents
  and the database.
* **Misleading debug line in the HTTP client:** `chat --debug` always prints `docs=[]
  guardrails=[]`, because `POST /chat` does not return the retrieved documents or the
  guardrail events (blocked turns show `blocked=True` but `guardrails=[]`). The
  screenshots drop those two fields.
* The status shortcut said "submitted 0 min ago" for a request submitted about 30 s
  earlier (minutes rounded down).
* The first booking attempt (EV space tomorrow 10-12) was refused correctly: all four EV
  bays are booked in the demo data. The `REST` approval ignores the `admin` field of the
  body; `decided_by` is always `rest`. Seed row #3 ("Maria R.") shows up in the admin
  agent's pending list (fictional demo data).
* `/pipeline/health` stays `ok` while an export is still being retried; it turns
  `degraded` only after `MCP_MAX_SEND_ATTEMPTS` (5 attempts, ~30 s here) - by design.

Not part of this run: the pipeline evaluation and the load test with OpenAI (both are
offline), Docker Compose, Telegram and the `/docs` page.

## Presentation

[`docs/CityPark_Stage4_Presentation.pptx`](docs/CityPark_Stage4_Presentation.pptx) /
[`.pdf`](docs/CityPark_Stage4_Presentation.pdf): 5 slides with speaker notes (title,
problem, solution with the graph and the measured numbers, examples from the real run
plus the offline load test, thank you + quickstart). Screenshots:
[`docs/screenshots/`](docs/screenshots/).

## Changes to stages 2 and 3

Three additive, backwards-compatible hooks, each with tests in its own stage:

* stage 2 `build_hitl_chatbot(..., graph_factory=None, chatbot_cls=HitlChatbot)`: the
  defaults keep today's behaviour. Without it stage 4 would have to copy the wiring.
* stage 3 `ExportStore.claim(reservation_id, now, lease_s=...)`: the lease CAS of
  `claim_due`, for one id.
* stage 3 `ReservationExporter.export_one(reservation_id) -> ExportAttempt`
  (`written | duplicate | skipped | deferred | failed | busy`): claim + the existing
  `_export`; `_export` itself is unchanged. A row that is not claimable because an
  earlier attempt failed (retry back-off) is `deferred` at once; only a first-attempt
  lease held by another worker is `busy` (then the node polls). Before, the node waited
  the whole `PIPELINE_RECORD_WAIT_S` for a back-off that could not end in time, holding
  the conversation lock (5 s per approval during an MCP outage).

Fixes found by the stage 4 review and load test (behaviour of stages 2/3 otherwise
unchanged, each with a regression test in its own stage):

* `EscalationStore.mark_failed` (stage 2) and `ExportStore.mark_failed` (stage 3) read
  and then write the row. As deferred SQLite transactions they failed with `database is
  locked` (SQLITE_BUSY_SNAPSHOT, no busy handler) when another connection committed in
  between: ~80 % of calls in a 3-thread contention test, and in every C3 run. They now
  open the transaction with `BEGIN IMMEDIATE` (stage 1's `sqlite_begin` option, as
  `create_reservation` does; `FOR UPDATE` on server databases). Tests
  `test_mark_failed_under_write_contention_never_raises_database_locked` (stage 2
  `test_store.py`, stage 3 `test_outbox.py`) failed before the fix.
* stage 2 `HitlChatbot` kept one lock per thread id ever seen (unbounded); now
  `ThreadLocks` removes the entry when the last turn leaves
  (`test_thread_locks_are_released_when_unused_and_still_serialise`).
* `opentelemetry-api>=1.44,<1.46` is pinned in stages 2, 3 and 4: fastapi 0.165's
  built-in telemetry passes positional arguments that opentelemetry-api 1.46 made
  keyword-only, so every request failed with 500 in a fresh install. The Dockerfiles
  install from these pyproject files, so the images get the same bound.

## Known limitations

* **Detached customers** (they chat on while waiting) leave the graph before the decision;
  their approval is written by the worker, not by `record_reservation`. Keeping them in
  the graph would need a second interrupt or a change of stage 2's detach semantics.
* **Single orchestrator per checkpoint file** (enforced by the lock). The chat API holds
  the graph state in this one process; horizontal scaling would need a server-side
  checkpointer (e.g. Postgres) and a different owner model.
* **Shared chat key, no customer authentication:** see the
  [threat model](#customer-chat-threat-model). Conversations are isolated by signed,
  server-issued tokens; there is no per-person identity, no per-IP limit and no token
  expiry, and the global limits are shared by all customers.
* **Crash-recovery window:** a run stopped inside `record_reservation` is continued by
  the resumer only while the customer has not been notified. The line itself is always
  written by the outbox worker.
* **Offline numbers:** the load test uses a scripted LLM with no latency. A real OpenAI
  call adds roughly 0.5-3 s per LLM step (not measured in this report; a small real
  sample of 10 chat turns gave p50 2.2 s, p95 6.3 s, see [Real run](#real-run-openai)).
  An `--llm openai` load mode is not implemented.
* **Not verified here:** GitHub Actions (the workflow was not run), Python 3.11/3.12
  (the CI matrix; every local run here is Python 3.14.7), `docker compose up` of the new
  services with Milvus and OpenAI, real Telegram, and the evaluation or the load test
  with OpenAI (both run offline only). `serve` + the HTTP chat client + the admin agent
  with OpenAI ran once on localhost (see [Real run](#real-run-openai)). The
  `opentelemetry-api` 1.46 incompatibility was seen in a Docker build; the pin was not
  re-verified against a fresh online install of stages 2/3 here (offline).
