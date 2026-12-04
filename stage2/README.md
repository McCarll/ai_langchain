# Stage 2: Human-in-the-loop admin agent

Stage 2 adds a human administrator to the CityPark Central chatbot. When a customer
confirms a booking, the request is sent to the administrator. The administrator approves
or rejects it, and the customer is told the outcome in the same conversation.

> A 5-slide deck with real screenshots of a live run is in [docs/CityPark_Stage2_Presentation.pptx](docs/CityPark_Stage2_Presentation.pptx) (PDF copy: [docs/CityPark_Stage2_Presentation.pdf](docs/CityPark_Stage2_Presentation.pdf)).

| Assignment task | How it is done |
|---|---|
| A second LangChain agent for the administrator | `AdminAgent` (`admin_agent.py`) is a tool-calling agent: for free-text admin messages ("what is pending?", "reject the second one, we are full") the LLM is bound to LangChain tools (`bind_tools`) and decides in a bounded loop which of `list_pending_requests`, `get_reservation_request`, `propose_decision` to call, then answers the admin. Explicit commands (`approve 7`, `confirm 7`) run deterministically through the same tools without an LLM. The approval request itself is a template. |
| The chatbot sends the request to the admin and receives confirm/refuse | Outbox table `escalations` → worker → notifier (console by default, Telegram optional). The decision comes back through the REST API (`POST /admin/reservations/{id}/decision`, `POST /admin/reply`), a Telegram button or text, or the CLI (`parking-admin decide`). |
| Escalation only after the first agent has collected the details | The stage 1 graph runs unchanged as a **subgraph**. A conditional edge escalates only once stage 1 has stored a *confirmed* reservation (`last_reservation_id`). The parent graph then pauses with LangGraph **`interrupt()`** and resumes with **`Command(resume=...)`** on the same `thread_id`. |

Stage 2 depends on stage 1 as an installed package (`parking_bot`). No stage 1 code is
copied. Stage 1 gained only small, backwards-compatible extension points: decision columns
plus an in-place migration, the privileged `ReservationAdminRepository`, a
`build_chatbot(graph_builder=...)` hook, WAL mode plus a parallel-safe schema set-up
(`run_schema_transaction`) for file databases, and `py.typed`.

## How it works

```mermaid
sequenceDiagram
    autonumber
    actor U as Customer
    participant C as Chat process<br/>HitlChatbot (agent 1)
    participant DB as Shared SQLite<br/>reservations + escalations
    participant W as Admin process<br/>worker + REST API
    participant N as Notifier<br/>console / Telegram
    actor A as Administrator
    participant AG as AdminAgent (agent 2)

    U->>C: name, plate, period ... "yes"
    C->>DB: stage 1 stores reservation (pending)
    C->>DB: queue_for_admin: INSERT escalation (idempotent)
    Note over C: await_admin: interrupt() - thread paused (checkpointed)
    W->>DB: dispatch_queued()
    W->>AG: compose_request(record) - template, no LLM
    W->>N: send_request(message + buttons)
    N->>A: "New request #7 ... approve 7 / reject 7"
    A->>W: REST decision / Telegram button / command "approve 7"
    A->>AG: free text "reject the second one, we are full"
    AG->>AG: LLM tool calls: list_pending_requests -> propose_decision
    AG->>A: "Prepared, NOT recorded yet: REJECT #8 ... reply confirm 8"
    A->>W: "confirm 8"
    W->>DB: decide(): atomic pending -> approved/rejected
    C->>DB: sync(): decision found
    Note over C: Command(resume={kind: decided}) - same thread_id
    C->>DB: mark_user_notified (compare-and-set: delivered at most once)
    C->>U: "Good news, John! ... APPROVED"
```

The parent graph (`hitl_graph.py`):

```
START -> chat (compiled stage 1 graph) --new confirmed reservation--> queue_for_admin -> await_admin -> END
                                       --otherwise-----------------> END
```

* **Durable pause.** `await_admin` calls `interrupt({"type": "admin_approval", "reservation_id": 7, ...})`.
  The thread waits in the checkpointer (SQLite for `chat`), so it survives restarts.
  Nothing with side effects runs before `interrupt()`, because the node re-runs from the
  top on resume. The enqueue happens in the previous node, which runs once.
* **The database is the source of truth.** The two processes share only the SQL database:
  the `reservations` rows (with `decided_at/by`, `decision_reason`, `user_notified_at`)
  and the stage-2-owned `escalations` outbox. The admin process never touches the graph.
  The chat process resumes its own threads lazily: `HitlChatbot.sync()` runs at the start
  of every `ask()`, and a REPL poller runs it every `ADMIN_NOTICE_POLL_S`.
* **While waiting.** If the customer asks about the status ("any news?", "#7"), they get a
  deterministic status reply and the thread stays paused. Any other message *detaches* the
  wait (`Command(resume={"kind": "detached"})`; the request stays pending) and is answered
  normally, so a message is never lost to a pending interrupt. A later decision still
  arrives as a notice.
  Only genuine status questions count ("any news?", "has my booking been approved?",
  "#7"); "can I confirm the price?" or "is there an admin fee?" reach stage 1 as usual,
  and the status shortcut still runs stage 1's input guardrail.
* **Timeout.** After `ADMIN_DECISION_TIMEOUT_S` the escalation is marked as timed out, by
  the worker's sweep or by the chat process itself (computed from the queue time, so the
  customer is told even when the admin process is down). The chat resumes with
  `{"kind": "timeout"}` and tells the customer that the request stays PENDING and gives
  the help line. The admin gets a reminder after `ADMIN_REMINDER_AFTER_S`. A late
  decision is still delivered. Optional: `ADMIN_AUTO_REJECT_AFTER_S` rejects unanswered
  requests (`decided_by=system:timeout`; a race with a human decision is skipped).
* **Delivery guarantees.**
  * Decisions: compare-and-set under `BEGIN IMMEDIATE`, exactly one wins. The same
    decision again returns `applied=false`; a different decision returns 409.
  * Admin channel: *at least once*. Enqueueing is keyed by `reservation_id`; a row is
    claimed with a lease before sending, so a crash between send and `mark_sent` leads
    to one duplicate message, not a lost one. Failed sends back off 2, 4, 8 ... s capped
    at `ADMIN_RETRY_MAX_BACKOFF_S` and are **never given up** while the request is
    pending. After `ADMIN_MAX_SEND_ATTEMPTS` failures the row is `failed`: logged at
    ERROR, `/health` reports `degraded`, retries continue. `POST .../resend` resets it.
  * Customer notice: *at most once* (CAS on `user_notified_at` before the text is
    returned; a crash in that moment loses the notice text, not the decision).
  * Telegram replies: *at most once* (update offset acknowledged when fetched); if
    handling a reply fails the admin is told to send it again.

## Setup

Python ≥ 3.11. Install stage 1 first: it is a dependency, not a copy.

```bash
cd stage2
python3 -m venv .venv && source .venv/bin/activate
pip install -e "../stage1[nlp]"     # stage 1 as a package (+ spaCy model for Presidio)
pip install -e ".[dev]"
cp .env.example .env                # set ADMIN_API_KEY; OPENAI_API_KEY comes from stage1/.env
python -c "import secrets; print(secrets.token_urlsafe(32))"   # a suitable ADMIN_API_KEY
```

You can also install both into stage 1's existing venv:
`source ../stage1/.venv/bin/activate && pip install -e ".[dev]"`.

Both stages read `stage1/.env`, so one `OPENAI_API_KEY` serves both. By default, both
processes use stage 1's `stage1/var/parking.db` and its Milvus Lite file. Run
`python -m parking_bot.cli ingest` in `stage1/` once to fill the knowledge base.

> **Milvus Lite allows one process per file.** Run `ingest` and `chat` one after another, or set
> `VECTOR_DB_URI=http://localhost:19530` (the compose stack does this) to share a Milvus server.
> A fresh database also contains seeded demo bookings (e.g. a pending request #3), so in the
> live demo name the id of your own booking ("approve request 7") instead of "the first one".

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_API_KEY` | – (required for `serve`) | `X-API-Key` for every `/admin/*` route; ≥ 16 characters, placeholders refused, compared in constant time |
| `ADMIN_API_HOST` / `ADMIN_API_PORT` | `127.0.0.1` / `8000` | bind address of `serve` |
| `ADMIN_NOTIFIER` | `console` | `console` or `telegram` |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ADMIN_CHAT_ID` | – | required for `telegram`; only that private chat is obeyed |
| `ADMIN_DECISION_TIMEOUT_S` | `900` | the user is told "no answer yet" after this |
| `ADMIN_REMINDER_AFTER_S` | `300` | admin reminder (must be < timeout) |
| `ADMIN_AUTO_REJECT_AFTER_S` | `0` (off) | auto-reject unanswered requests (≥ timeout) |
| `ADMIN_SWEEP_INTERVAL_S` / `ADMIN_NOTICE_POLL_S` | `2` / `2` | worker loop / chat notice poller |
| `ADMIN_MAX_SEND_ATTEMPTS` | `5` | failures after which a request is `failed` (degraded health); still retried |
| `ADMIN_RETRY_MAX_BACKOFF_S` | `60` | cap of the send back-off |
| `ADMIN_INCLUDE_FULL_NAME` | `false` | admin sees "John S." (data minimisation) |
| `ADMIN_LLM_ENABLED` | `true` | tool-calling agent for free-text admin messages (only with `OPENAI_API_KEY`); `false` = commands only |
| `ADMIN_AGENT_MAX_ROUNDS` | `4` | LLM tool rounds per admin message (then one forced answer without tools) |
| `ADMIN_PROPOSAL_TTL_S` | `600` | how long an agent-prepared decision waits for `confirm <id>` |
| `CHECKPOINT_DB_PATH` | `stage2/var/hitl_checkpoints.db` | HITL graph checkpoints (separate from stage 1) |

All stage 1 variables (`OPENAI_API_KEY`, `DATABASE_URL`, `VECTOR_DB_URI`,
`GUARDRAILS_BACKEND`, ...) apply as well.

## Usage

```bash
parking-admin demo --offline --scenario approve   # single process, no key, no network; admin agent
parking-admin demo --offline --scenario reject    # rejection with the admin's reason via the agent
parking-admin demo --offline --scenario timeout   # no answer -> user told -> late approval
parking-admin demo --scenario approve             # same flow with the real OpenAI model

parking-admin init-db                     # create/upgrade + seed the shared database (idempotent)
parking-admin serve [--host H --port P]   # admin REST API + worker (console notifier output here)
parking-admin chat [--thread-id ID] [--debug] [--no-persist]   # customer chat (needs OPENAI_API_KEY)
parking-admin pending                     # requests waiting for a decision (reads the DB directly)
parking-admin decide 7 approve            # or: decide 7 reject --reason "full that day"
```

The live two-terminal demo is printed by `scripts/demo_live.sh`. In short: run
`parking-admin serve` in terminal 1 and `parking-admin chat` in terminal 2, then book a
space. The request appears in terminal 1. Approve it with `curl` or Swagger
(`http://127.0.0.1:8000/docs`). Terminal 2 then prints
`[admin] Good news, John! ... APPROVED`.

In offline mode both LLMs are scripted (`offline.py`), but the admin agent's loop is the
real one: the scripted model emits tool calls, the tools run against the database, and
the result goes back to the model. Shortened output of
`parking-admin demo --offline --scenario approve`:

```text
you> yes
bot> Thank you, John! Your reservation request #1 for space B1-01 (standard) from Sat 05 Dec 2026 09:00
     to Sat 05 Dec 2026 17:00 for car AB-123-CD has been submitted. Its status is PENDING until an
     administrator confirms it.
     [waiting for the administrator: request #1]
--- worker: dispatching queued requests ---
[ADMIN CONSOLE]
  New parking reservation request #1
  Customer: "John S."
  Car: "AB-123-CD"
  Space: B1-01 (standard)
  Period: Sat 05 Dec 2026 09:00 - 17:00
  Est. price: 28.00 EUR
  Other free standard spaces in that period: 22
  Reply "approve 1" or "reject 1 <reason>" (or tap a button).
  Customer-supplied values are quoted as data.
you> any news on my booking status?
bot> Your reservation request #1 is still waiting for the administrator's decision (submitted 0 min ago). ...
admin> what is waiting for me?
[admin agent] 1 request(s) waiting:
[admin agent] #1 John S., car AB-123-CD, space B1-01, 2026-12-05T09:00:00 - 2026-12-05T17:00:00
     [LLM calls: 2; tools: list_pending_requests]
admin> approve the first one
[admin agent] I prepared that decision; it is not recorded yet.
[admin agent] Prepared, NOT recorded yet: APPROVE request #1 (John S., car AB-123-CD, Sat 05 Dec 2026
              09:00 - 17:00). Reply "confirm 1" within 10 min to apply it.
     [LLM calls: 3; tools: list_pending_requests, propose_decision]
admin> confirm 1
[ADMIN CONSOLE] Request #1 approved (console).
[admin agent] Request #1 approved.
bot> [notice] Good news, John! Your reservation request #1 for space B1-01 (standard), Sat 05 Dec 2026
     09:00 - 17:00, car AB-123-CD has been APPROVED by the administrator.
```

### REST API

Every `/admin/*` route needs the `X-API-Key` header (401 otherwise). `/health` is the only
open route: liveness plus `ok`/`degraded`, no counts. Interactive docs: `/docs`.

| Method & path | Body | Responses |
|---|---|---|
| `GET /health` | – | 200 `{status: "ok"\|"degraded", version}` (`degraded` = a request could not be delivered to the admin channel) |
| `GET /admin/health` | – | 200 `{status, version, pending, queued, sent, failed, notifier}` |
| `GET /admin/reservations/pending` | – | 200 list (oldest first; name shown as "John S.") |
| `GET /admin/reservations/{id}` | – | 200 / 404 |
| `POST /admin/reservations/{id}/decision` | `{"decision": "approve"\|"reject", "reason"?: str ≤200, "decided_by"?: str}` | 200 `{applied, reservation}` (`applied=false` = replay) / 404 / 409 already decided differently or double booking / 410 approve after the period ended / 422. `decided_by` is a self-reported label stored as `rest:<label>` (one shared key cannot identify a person) |
| `POST /admin/reply` | `{"text": "approve the second one"}` | 200 `{reply, intent, applied, proposals, tool_calls}`: a command or free text for the admin agent |
| `POST /admin/reservations/{id}/resend` | – | 202 re-queued / 404 / 409 already decided |

```bash
curl -H "X-API-Key: $ADMIN_API_KEY" localhost:8000/admin/reservations/pending
curl -X POST -H "X-API-Key: $ADMIN_API_KEY" -H 'content-type: application/json' \
     -d '{"decision":"reject","reason":"private event"}' localhost:8000/admin/reservations/7/decision
```

### Telegram (optional)

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy the token.
2. Send any message to your bot, then open
   `https://api.telegram.org/bot<token>/getUpdates` and copy `message.chat.id`.
3. Set `ADMIN_NOTIFIER=telegram`, `TELEGRAM_BOT_TOKEN=...` and `TELEGRAM_ADMIN_CHAT_ID=...`,
   then run `parking-admin serve`.

Requests arrive as HTML messages with **Approve** / **Reject** buttons. The worker reads
replies by long polling (`getUpdates`), so no public URL or webhook is needed. Text replies
go through the admin agent like `/admin/reply` (`reject 7 full`, "what is pending?",
"approve the first one" -> `confirm 7`). Only the configured **private** chat is obeyed
(sender id = chat id, for buttons and text); updates from anyone else, including other
members of a group, are dropped and counted, and their content is never logged.

## The admin agent

Two inbound paths, one set of LangChain tools (`admin_agent_tools.py`):

| Admin message | Path | LLM | Effect |
|---|---|---|---|
| button, REST decision, `parking-admin decide` | direct | no | decision recorded |
| `approve 7`, `reject 7 <reason>`, `list`, `help` | regex command -> `record_decision` / `list_pending_requests` | no | decision recorded / list |
| free text: "what is pending?", "approve the second one", "reject John's, we are full" | tool-calling loop | yes | answer; at most a **proposal** |
| `confirm 7` | regex command -> `record_decision` with the stored proposal | no | proposal applied |

* **The loop** (`AdminAgent.run`): system prompt + admin text -> `llm.bind_tools(tools)`
  -> for each tool call the tool is executed and its JSON result appended as a
  `ToolMessage` -> repeat until the model answers, at most `ADMIN_AGENT_MAX_ROUNDS`
  rounds and 5 calls per round; then one final call with `tool_choice="none"` forces an
  answer. Unknown tools and invalid arguments are reported back to the model. Any LLM
  error ends the turn with "could not process", never with a guess.
* **The LLM can read and propose, never decide.** `propose_decision` validates that the
  request exists and is pending and refuses conditional approvals ("approve but only
  until 18:00"); it stores a proposal in the admin process. The reply always ends with a
  deterministic line: `Prepared, NOT recorded yet: REJECT request #8 (Eve K., car ...,
  period) with reason "...". Reply "confirm 8" within 10 min to apply it.` Only that
  explicit command, sent by the administrator, writes the decision (`decided_by` = the
  confirming sender). A newer proposal or an explicit `approve/reject <id>` replaces an
  older proposal; proposals expire after `ADMIN_PROPOSAL_TTL_S` and do not survive a
  restart of `serve` (in memory, one admin process).
* **Ambiguity rules.** Every command that writes names the request id. A bare "ok",
  "yes", "no", "approve" or "reject, we are full" is never a decision: without an LLM the
  admin is shown the exact command (`"approve 7" or "reject 7 <reason>"`); with the LLM
  the agent asks which request is meant when several are pending, and anything it
  prepares still needs `confirm <id>`. Ids must be standalone numbers ("approve 12:30" is
  not "approve 12").
* **Prompt injection.** Tool results contain customer-supplied values (first name +
  initial, plate) after the stage 2 sanitiser; the system prompt marks them as data. Even
  a successful injection can only produce a visible proposal, which the human must
  confirm by id.
* **Corrections.** A recorded decision cannot be changed through any channel (a different
  decision returns 409), because the customer may already have been told. To correct a
  mistake, contact the customer (help line) and fix the row by hand; this is a known
  limitation, not a hidden path.
* **Outbound** request messages and the customer-facing outcome are deterministic
  templates (`messages.py`): what the admin decides on is exactly what is stored.
  Customer fields are NFKC-normalised, stripped of control, bidi and zero-width
  characters, truncated, HTML-escaped for Telegram and quoted. The outcome text passes
  stage 1's output guardrail (own name/plate allow-listed).

A real run with `gpt-4o-mini` (4 admin messages, two pending requests; 8 LLM calls in
total) behaved as intended: "what is waiting for me?" called `list_pending_requests` and
summarised both; a bare "ok" asked which request was meant (no tool call, no proposal);
"reject the second one, the car park is closed for maintenance" called
`list_pending_requests` -> `propose_decision(2, reject, reason)` and nothing was recorded
until `confirm 2`; "approve the first one but only until 15:00" was refused as a
modification. (Single manual run, not part of CI.)

## Extension hook (used by stage 3)

`AdminService(..., extensions=[...])` (also a public, mutable `service.extensions` list)
accepts objects implementing `parking_admin.extensions.AdminExtension`:
`on_decision(record, result)` is called right after `decide` committed a decision (also for
an idempotent replay, so a lost side effect can heal), `tick()` runs once per worker round
(after dispatch and sweep, via `AdminService.tick_extensions`), and `health()` returns
`{"degraded": bool, ...}`. Any degraded extension turns `/health` into `degraded`;
`/admin/health` shows the details under `extensions`. An extension that raises is logged
(type only) and can never break or roll back a decision or stop the worker. Without
extensions stage 2 behaves exactly as before. Stage 3 plugs its MCP exporter in here.

## Security notes

* API key comparison uses `hmac.compare_digest`. `serve` refuses to start without a key,
  with a key shorter than 16 characters or with a documentation placeholder. Secrets are
  `SecretStr`, never logged, and redacted from stored error texts. SQL errors are logged
  without bound parameters (`hide_parameters=True`), and inbound-handling errors are
  logged by exception type only.
* The Telegram token lives only in the HTTP client's base URL. `httpx`/`httpcore` loggers
  are pinned to WARNING, because httpx logs full URLs at INFO.
* Privileged queries live in `ReservationAdminRepository` (stage 1). Only the admin
  process uses it; the customer chatbot's LLM tools still receive only
  `ParkingRepository`, which never returns other customers' data.
* PII minimisation towards the admin channel: first name + initial, plate (needed at the
  gate), space and period. No thread id, e-mail or phone.

## Package structure

```
stage2/
├── pyproject.toml  Dockerfile  .env.example  README.md
├── src/parking_admin/
│   ├── config.py             AdminSettings(Settings): one .env for both stages
│   ├── models.py             pydantic DTOs (AdminDecision, AdminIntent, DecisionProposal, ReservationView, ...)
│   ├── sanitize.py           clean_field, html_escape_field, redact_secrets, display_name
│   ├── store.py              EscalationStore: outbox `escalations` (idempotent, leased claims, CAS, retries)
│   ├── messages.py           deterministic admin request / customer outcome templates
│   ├── admin_agent.py        AdminAgent: command parser + bounded tool-calling loop (bind_tools)
│   ├── admin_agent_tools.py  tools: list_pending_requests, get_reservation_request, propose_decision (LLM) /
│   │                         record_decision (commands only)
│   ├── service.py            AdminService: dispatch, decide, sweep, admin messages, proposals, health
│   ├── notifier/             Notifier protocol, ConsoleNotifier, TelegramNotifier, factory
│   ├── hitl_graph.py         parent graph: stage 1 subgraph -> queue_for_admin -> await_admin (interrupt)
│   ├── chatbot.py            HitlChatbot: ask / sync / collect_notices / is_waiting; build_hitl_chatbot
│   ├── api.py                FastAPI app (X-API-Key auth), lifespan starts the Worker
│   ├── worker.py             dispatch + sweep loop, inbound (Telegram) polling thread
│   ├── cli.py                parking-admin init-db | serve | chat | pending | decide | demo
│   ├── demo.py               single-process scripted end-to-end demo
│   ├── offline.py            ScriptedChatModel, ScriptedBrain, ScriptedAdminBrain (tool calls; no key)
│   └── evaluation.py         HITL scenario evaluation (used by eval/run_hitl_eval.py)
├── eval/run_hitl_eval.py     -> eval/report.md (generated from a real run only)
├── scripts/demo_live.sh      prints the live two-terminal demo commands
└── tests/                    pytest, fully offline
```

## Testing and evaluation

```bash
pytest                       # fully offline (scripted LLMs, httpx.MockTransport, local subprocesses)
pytest --cov                 # 90% floor
ruff check . && ruff format --check . && mypy
python eval/run_hitl_eval.py --mode offline   # 8 scenarios with named checks -> eval/report.md
```

At the time of writing: 164 tests, 97% coverage. There are at least two tests per module.
Highlights:

* **Cross-process end to end** (`test_cross_process.py`): a chat *process* books and exits
  while paused in `interrupt()`; a real `parking-admin serve` process (uvicorn + worker)
  dispatches the request and receives the REST decision; a restarted chat process
  restores the graph from the SQLite checkpoint and delivers the notice exactly once.
* The admin agent loop with a scripted tool-calling model: tool order, tool results fed
  back, round limit + forced answer, unknown tools / bad arguments, LLM failure, and the
  proposal -> `confirm` flow (expiry, supersede, refusal of decided or conditional
  requests, bare "ok/yes/no" never deciding).
* Concurrency: 16 deciders with separate engines on one file DB (exactly one applied),
  leased claims (a second worker does not send the same request), concurrent resumes and
  notice collection; stage 1 also tests 6 processes initialising one fresh database file.
* Status vs. info questions while waiting (the reviewer's false positives), the chat-side
  timeout without the admin process, Telegram payloads/callbacks/group senders through a
  fake Bot API (the token never appears in logs), API status codes (401/404/409/410/422).

The evaluation (`eval/report.md`, generated by the script, never edited by hand) runs 8
scenarios through the real components and asserts named checks per scenario (database
status, number and content of customer notices, admin-agent tools and LLM calls): agent
approve (list -> propose -> confirm), agent reject with reason, bare acks never decide,
timeout + late approve, status vs. info question while waiting, duplicate decision,
notifier outage (degraded -> retried -> sent once) and a chat restart on file DB +
`SqliteSaver`. `--mode openai` drives both agents with the real model.

CI (`.github/workflows/ci.yml`) runs a `[stage1, stage2]` matrix. For stage 2 it installs
`../stage1[nlp]` first, then runs ruff, format check, mypy, pytest with coverage, the
three offline demo scenarios and the offline evaluation. It then builds this image (from
the repository root), smoke-tests `demo --offline`, validates `docker compose config` and
starts `serve` in a container to check `/health` (200, `ok`) and `/admin/health` (401
without the key).

## Docker

```bash
docker build -f stage2/Dockerfile -t ai-langchain/stage2 .       # from the repository root
docker run --rm ai-langchain/stage2 demo --offline

# ADMIN_API_KEY=<random, >= 16 chars> must be in stage2/.env (compose reads it via env_file)
docker compose up -d admin-api          # runs db-init once; API on :8000; logs show the requests
docker compose run --rm hitl-chat       # customer chat (starts Milvus, ingest and admin-api first)
```

All compose services share the `parking_var` volume, so they share one SQLite database.
`db-init` (`parking-admin init-db`) creates and seeds it before `admin-api` starts;
`hitl-chat` waits for `stage1-ingest` and a healthy `admin-api`. Schema set-up runs in one
`BEGIN IMMEDIATE` transaction with lock retries, so services that still start at the same
time (e.g. `stage1-ingest` and `db-init`) neither fail with "database is locked" nor seed
twice. Store updates that read a row and then write it (`EscalationStore.mark_failed`)
also start with `BEGIN IMMEDIATE`: as deferred transactions they failed with "database is
locked" whenever another connection committed between the read and the write (found by
stage 4's load test; regression test in `tests/test_store.py`). The Docker `HEALTHCHECK` is liveness only; `degraded` is visible in the `/health`
body and the logs. SQLite WAL needs a local volume (not a network file system).

## Known limitations

* Exactly one chat process per checkpoint database. Resumes are serialised per thread
  inside that process (a lock per conversation, kept only while a turn runs), and the
  admin process never resumes graphs.
* `opentelemetry-api` is pinned `<1.46` in `pyproject.toml`: fastapi 0.165's built-in
  telemetry passes positional arguments that 1.46 made keyword-only, which made every
  API request fail with 500 in a fresh install. Remove the pin once fastapi is fixed.
* One `serve` process per database is the supported set-up: sends are leased, but agent
  proposals live in that process's memory (lost on restart; the admin then sends the
  explicit command).
* Dispatch to the admin channel and reminders need the `serve` process; if it is down,
  requests wait in the outbox (the customer still gets the timeout notice).
* No "modify and approve" and no correction of a recorded decision (see the admin agent).
* The schema migration is additive only (new nullable columns; no renames, drops or
  schema version).
* No SMTP channel. Inbound e-mail replies would need IMAP or a public link; the
  `Notifier` protocol allows adding one.
* A decision that arrives after the customer has left the wait (detach or timeout) is
  delivered as a notice. It is not written into the LangGraph conversation history.
* Demo reservations seeded by stage 1 get `created_at` from SQLite (UTC), so their
  "waiting" age is off by the UTC offset. Real bookings use the application clock.
