# Stage 3: approved reservations written by a secured MCP server

When the administrator (the stage 2 admin agent + a human) **approves** a reservation, the
details are written to a text file by an **MCP server**, one line per approval:

```
Name | Car Number | Reservation Period | Approval Time
John Smith | AB-123-CD | 2030-01-08 09:00 - 2030-01-08 17:00 | 2030-01-07 10:05:12+01:00
```

(The first line is the column legend of this README, not a file line; the file contains
entries only unless `MCP_FILE_HEADER=true`.)

Package `parking_mcp` depends on stage 1 (`parking_bot`) and stage 2 (`parking_admin`) as
installed packages; nothing is copied. The MCP server is built with the **official MCP
Python SDK** (`mcp.server.fastmcp.FastMCP`, streamable HTTP transport, which is a
Starlette/ASGI app like FastAPI) behind our own ASGI security middleware. The admin
process talks to it with the SDK's client (`ClientSession` + `streamable_http_client`).

| Assignment requirement | Where it is solved |
|---|---|
| MCP server that writes confirmed reservations | `server.py`: FastMCP server, the single tool `record_confirmed_reservation` |
| Triggered when the administrator (second agent) approves | stage 2 `AdminService.decide` calls the `ReservationExporter` extension (`exporter.py`); a worker tick writes through MCP |
| Format `Name \| Car Number \| Reservation Period \| Approval Time` | `formatting.py` (server side), exact examples below |
| Secure against unauthorized access | Bearer key (constant time), Host/Origin allow-lists, body/rate limits, one tool, fixed path (`security.py`, `config.py`) |
| Reliable | outbox + leased retries (`outbox.py`), idempotent intent journal + fsync + file lock (`sink.py`), reconciler, health |
| Integrated with the previous agents | `parking-mcp serve-admin` = stage 2 admin API + worker + exporter; stage 1/2 chat unchanged |
| Tests (>= 2 per module), CI/CD, README | `tests/` (198 tests, 97% coverage), `.github/workflows/ci.yml`, this file |

## Presentation

A 5-slide deck with speaker notes: [pptx](docs/CityPark_Stage3_Presentation.pptx) / [pdf](docs/CityPark_Stage3_Presentation.pdf).
Its screenshots are real command output (no invented text) and live in
[`docs/screenshots/`](docs/screenshots/). Slide 4 shows the run with OpenAI (`real_*.png`, see
[Real run](#real-run-openai)). The earlier screenshots come from a live run of `serve-mcp` + `serve-admin` as separate
processes on localhost without an LLM ([02 approved line](docs/screenshots/02_output_file.png),
[03 unauthorized 401/403](docs/screenshots/03_unauthorized_401.png),
[04 server down, retry, written once](docs/screenshots/04_mcp_down_retry.png),
[06 hostile name](docs/screenshots/06_hostile_name_inert.png)), plus the offline demo
([01](docs/screenshots/01_demo_approve.png)) and the test/eval run
([05](docs/screenshots/05_tests_eval.png)).

## Real run (OpenAI)

On 4 December 2026 all three stages ran with the models from the settings (`gpt-4o-mini`,
`text-embedding-3-small`). Each stage ran as its own process on localhost, used random keys and
wrote to a throwaway database, vector store and output file. The screenshots were rendered from
the captured terminal output:

* **Stage 1** ([01](docs/screenshots/real_01_chat_info.png), [02](docs/screenshots/real_02_chat_reservation.png),
  [03](docs/screenshots/real_03_guardrails.png)): `ingest --rebuild` embedded 9 documents (25
  chunks; `staff_notes` skipped). Saturday hours (07:00-23:59) and the three hourly prices were
  correct. "No EV space free tomorrow 10-12" was also correct, because all four EV bays are booked
  in the demo data. The intake turned *Anna Becker / M-AB-4821 / tomorrow 9-17* into pending
  request #7 at 28.00 EUR (the daily cap), and "What are my reservations?" listed it. A prompt
  injection, a staff-notes probe and a "who booked under John Smith" probe were blocked by the
  input rules before any LLM call.
* **Stages 2 + 3** ([04](docs/screenshots/real_04_admin_approve.png), [05](docs/screenshots/real_05_output_file.png),
  [07](docs/screenshots/real_07_admin_agent.png), [08](docs/screenshots/real_08_unauthorized_retry.png),
  [06 API docs](docs/screenshots/real_06_admin_api_docs.png)): `parking-admin chat`,
  `parking-mcp serve-admin` and `parking-mcp serve-mcp` (started with only its own settings) ran
  as separate processes. #7 was approved over REST, and its line appeared about 1 s later.
  #8 went through the admin agent: it listed the pending requests (tool `list_pending_requests`),
  answered "ok" with a clarifying question, and for "please approve 8" only called
  `propose_decision`. The file stayed at one line until `confirm 8`. #9 was rejected: the
  customer got the reason and nothing was written. #10 was approved while the MCP server was
  stopped. It stayed `queued` (3 attempts, `unreachable`) and was written exactly once after the
  restart. Calls without a key or with a wrong key got 401 from both the admin API and the MCP
  server.
* **What went wrong:**
  * The admin agent called both pending requests "standard", although one of them is an EV space.
  * In two of four booking summaries, the stage 1 output PII filter masked the name and swallowed
    the line break: `- Name: <PERSON> number: HH-TF-307`. spaCy's `PERSON` span runs past the
    newline ("Tom Fischer\n- Car"), so the allow-list rule for the user's own values does not
    apply. The booking itself and the file line are correct. It can be reproduced without an LLM
    via `create_guardrails(Settings()).check_output("Please confirm your reservation:\n- Name: Tom Fischer\n- Car number: HH-TF-307", ["Tom", "Fischer", "HH-TF-307"])`.
  * Approving seed demo row #3 (thread `seed`) returned `applied` but exported nothing, and the
    row went back to `pending`. This is by design: demo rows are re-placed whenever a process
    starts, and they are never exported.

## How it works

```mermaid
sequenceDiagram
    actor U as Customer
    participant C as Chat process (stage 1 graph in stage 2 HITL graph)
    participant DB as Shared SQLite
    participant A as Admin process (serve-admin: API + worker + exporter)
    participant M as MCP server (serve-mcp)
    participant F as confirmed_reservations.txt
    U->>C: books ... "yes"
    C->>DB: pending reservation + escalation
    A->>A: admin agent prepares, human confirms ("confirm 7" / REST / Telegram)
    A->>DB: AdminService.decide: approved, decided_at  [COMMIT]
    A->>DB: extension hook: INSERT reservation_exports(7)  (no network)
    loop worker tick (ADMIN_SWEEP_INTERVAL_S)
        A->>DB: reconcile (approved but not queued) + claim row with a lease
        A->>M: initialize + tools/call record_confirmed_reservation (Bearer key)
        M->>M: Host/Origin -> auth -> rate -> body size -> validate -> clean + escape
        M->>F: lock -> repair -> dedupe(id + approval time) -> journal intent (fsync) -> append (fsync)
        M-->>A: {"ok": true, "outcome": "written" | "duplicate"}
        A->>DB: mark written (or back off and retry)
    end
    C->>U: "Good news, John! ... APPROVED" (independent of the file write)
```

* **The LLM never writes.** The admin agent can only *propose* a decision (stage 2
  invariant); the export is deterministic code that runs after a human decision has been
  committed. The MCP tool is *not* given to the LLM (that would open a prompt-injection
  path to the file).
* **Separate process, least privilege.** Only the MCP server can write the file (in
  compose only `mcp-server` mounts the output volume, and it has no access to the
  database or the OpenAI key); the admin process only holds the MCP key. Locally,
  `parking-mcp serve-mcp` reads `stage1/.env` and `stage2/.env` too (OpenAI key,
  Telegram token, `ADMIN_API_KEY` end up in its settings, although it never uses or
  exposes them); start it with `MCP_ENV_FILES=.env parking-mcp serve-mcp` (from
  `stage3/`) to load only its own file.
* **Asynchronous.** The decision and the customer notice are never delayed by the file
  or the MCP server; the line appears within one worker tick (default 2 s).
* **Delivery at least once, effect exactly once.** The admin side keeps an outbox
  (`reservation_exports`, primary key = reservation id); the server keeps a journal keyed
  by reservation id + approval time, so a retried call answers `duplicate` instead of
  writing twice, and a recreated database whose ids start at 1 again does not collide
  with old lines.

### Why this MCP implementation

| Option | Decision |
|---|---|
| Official `mcp` SDK, FastMCP, streamable HTTP, stateless + JSON responses | **chosen**: real protocol (handshake, `tools/list`, `tools/call`), official client, built-in Host/Origin protection, structured tool output; no sessions/SSE to harden |
| `fastmcp` 2.x/3.x (separate project) | extra dependency with a fast-moving API, nothing we need that the SDK lacks |
| Hand-written JSON-RPC on FastAPI | not interoperable MCP; FastMCP's app is Starlette (FastAPI's base) and is wrapped with ASGI middleware instead |
| Open-source filesystem MCP server (Node) | generic read/write/list tools = no least privilege, cannot enforce format, escaping or idempotency; stdio only (no auth) |
| Direct function call | kept as `MCP_EXPORT_MODE=file` and as the optional fallback, using the very same file writer |

The SDK is pinned to `mcp>=1.27,<2` (tested with 1.30.0; 2.x is a rewrite with a
different API).

## File format

* UTF-8, one line per approval, `\n` terminated, fields joined by ` | `.
* **Name** = `first last` (full name; the file is the system of record), **Car Number** =
  the stored plate.
* **Reservation Period** = `YYYY-MM-DD HH:MM - YYYY-MM-DD HH:MM` in car-park local time
  (the `TIMEZONE` of the **admin process**, default Europe/Berlin), without offset for
  readability.
* **Approval Time** = when the human decision was committed, local time **with** UTC offset:
  `2030-01-07 10:05:12+01:00` (summer: `+02:00`).
* The admin process sends both as ISO 8601 with the car-park offset; the server prints
  them **as sent** and does not convert them into its own `TIMEZONE` (which it does not
  use), so a server container with another zone setting cannot shift the printed times.
* Customer-controlled fields are made inert **by the server** (the client sends structured
  fields, never a line): NFKC, control/bidi/zero-width characters removed, every kind of
  whitespace incl. newlines collapsed to one space, truncated (name 100, plate 32), a
  leading `= + - @` gets a `'` (spreadsheet formula guard), then `\` -> `\\` and `|` -> `\|`.
  `parking_mcp.formatting.parse_line` decodes a line back into its 4 fields.

```
Evil \| X Mallory \| ZZ-999 | AB-123-CD | 2030-01-08 09:00 - 2030-01-08 17:00 | 2030-01-07 10:09:01+01:00
'=HYPERLINK("http://evil") | EV-002 | ...
```

Only structurally invalid data is refused (`invalid_input`): empty name/plate after
cleaning, `end <= start`, datetimes without offset, id < 1 or > 2^31 - 1.

## Reliability

| Failure | What happens |
|---|---|
| MCP server down / slow / 5xx / 401 after a key rotation | row stays `queued`, retried with back-off 2, 4, 8 ... s (capped at `ADMIN_RETRY_MAX_BACKOFF_S`); after `MCP_MAX_SEND_ATTEMPTS` it is `failed`: one ERROR log, `/health` = `degraded`, still retried; written once when the server is back |
| Admin process crashes after the decision commit, before the hook | the reconciler (every tick) queues approved rows missing from the outbox (last `MCP_RECONCILE_LOOKBACK_H` hours; older ones only via `parking-mcp backfill`) |
| Crash after the server wrote, before the reply / `mark_written` | the lease (`MCP_SEND_LEASE_S`) runs out, the retry gets `duplicate`: still one line |
| Server crash mid-write | the journal intent was fsync'd first; on the next append the torn half line is truncated and the retry writes it once |
| Two workers fail at the same moment | `mark_failed` (read, then write the attempt count and back-off) runs in a `BEGIN IMMEDIATE` transaction, so it waits for the write lock instead of failing with "database is locked" (before: the round failed and the row waited for the lease; regression test in `tests/test_outbox.py`) |
| Two workers / two processes / two containers on one volume | outbox claims are compare-and-set with a lease; the file is guarded by `threading.Lock` + an OS file lock (`filelock`), one `write(2)` per line on an `O_APPEND` fd |
| File rotated with `parking-mcp rotate-output` | file + journal archived as `<file>.<UTC time>`; the idempotency keys are carried into the new journal, so a late retry is still `duplicate` (see [Operations](#operations-and-recovery)) |
| File moved, deleted, truncated or the last line edited externally | `IntegrityError`: fail closed, server `/health` = 503 `degraded` (reason in the server log); recovery: inspect, then `parking-mcp rotate-output --accept-external-change` |
| Database recreated/restored (ids start at 1 again), file kept | key = id + approval time: the new approval is a new line (WARNING log), retries of either stay `duplicate` |
| `TIMEZONE` of the admin process changed between a write and its retry | key and fingerprint use the wall clock without offset: still `duplicate` |
| Same id + same approval time, different content | `conflict` (never written; ERROR log on the server; the row is `failed`) |
| Reservation cancelled before the export | `skipped`; nothing is written (the file is append-only) |
| Seed/demo rows (approved without a decision) | never exported |

One worker tick waits for at most one failing exchange (rows are claimed one at a time
and the round stops at the first transient error). That exchange is bounded by twice
`MCP_CLIENT_TIMEOUT_S` (handshake + call; 20 s with the default), during which stage 2's
own work in the same loop (reminders, timeouts, Telegram) waits; lower the timeout if
that matters more than slow links.

### Journal

`<file>.journal` (JSON lines, 0600, no customer data in clear):
`{"v":2,"id":7,"key":"2030-01-07T10:05:12","fp":"<sha256>","off":212,"len":89,"pre":0,"sha":"<sha256 of the line>"}`
(`key` = approval wall clock, `fp` = SHA-256 of the structured fields as sent). Before
every write, under the lock, the last intent is checked: file size >= its end ->
committed (hash must match); start <= size < end -> torn write, truncated; size < start
-> external truncation -> integrity error. An earlier intent is committed iff the next
one starts at or after its end. Same `(id, key)` + same `fp` = `duplicate`; same `(id,
key)` + other `fp` = `conflict`; same id + other `key` = a new approval, written.
After a rotation the new journal starts with `{"v":2,...,"carried":1}` records (keys
without a byte range). The parsed journal is cached per process and re-read when the
journal file is replaced (new inode). Version 1 journals (`id` + line `sha` only) are
still read and matched by id + line hash.

## Security

| Threat | Mitigation | Residual risk |
|---|---|---|
| Unauthenticated caller writes lines | `Authorization: Bearer <MCP_API_KEY>` (>= 32 chars, placeholders and the admin key refused at start), SHA-256 digests compared with `hmac.compare_digest` (length does not leak), loopback bind by default; failed attempts throttled per client address (401, then 429). The key is checked first: a valid key always passes, so bad requests from a shared address (NAT, reverse proxy) cannot lock the admin service out | one shared key = one identity; rotate with `MCP_API_KEY_PREVIOUS`. Guessing is prevented by the key length, not by the throttle. Behind a proxy all clients share one failure bucket (`X-Forwarded-For` is not trusted) |
| Browser / DNS rebinding against the local server | Host allow-list (loopback + `MCP_ALLOWED_HOSTS`, 421) and Origin allow-list (default: none, 403), checked by our middleware *and* the SDK; no CORS; only `POST /mcp` (GET/DELETE 405) | - |
| Forged lines/fields/formulas via name or plate | server-side cleaning + escaping, server builds the line, exactly 4 fields | - |
| Path traversal / arbitrary file write or read | path only from server config, resolved at start, symlink/directory refused, `O_NOFOLLOW`; the tool has no path argument; no read tool, no resources, no prompts; the client refuses a server whose `tools/list` is not exactly our tool | operator misconfiguration |
| DoS | auth (headers only) before the body is read, then the global rate limit for authenticated calls, then the body limit (`MCP_MAX_BODY_BYTES`, also chunked); field caps, `MCP_MAX_FILE_BYTES`, stateless server (no session table), uvicorn `limit_concurrency`; the public `/health` runs the file check at most every 5 s (cached), so a flood of it does not compete for the file lock | volumetric attacks need a proxy; `/health` itself is not rate limited (it is cheap) |
| Lost or duplicated reservation | outbox + lease + capped retries, idempotent id-keyed journal, fsync | bounded by disk durability |
| Tampering with the file | 0600 (or 0640), dir 0700, integrity check of the committed tail -> fail closed | an edit in the middle of the file is not detected (not a tamper-proof log) |
| Prompt injection into the admin agent | the LLM cannot record decisions or call the MCP tool | - |
| Secrets / PII in logs | no access log; the server logs id + outcome + duration only; tool errors carry a generic code; the client never echoes tool texts and redacts the key; the outbox stores codes, not data | - |
| PII at rest | access-restricted file, not logged; retention is an operator decision | - |

TLS is not terminated in-process: the server binds to loopback (or a private compose
network, published only on `127.0.0.1:8765`); put a TLS reverse proxy in front to cross
hosts.

## Setup

Python >= 3.11. Install order matters (stage 3 depends on stages 1 and 2):

```bash
cd stage3
python3 -m venv .venv && source .venv/bin/activate
pip install -e "../stage1[nlp]" && pip install -e ../stage2 && pip install -e ".[dev]"
cp .env.example .env        # set MCP_API_KEY (>= 32 random chars); ADMIN_API_KEY lives in stage2/.env
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Settings are read from `stage1/.env`, `stage2/.env`, `stage3/.env`, `./.env` (later wins).
The full list with comments is in [`.env.example`](.env.example); the important ones:

| Variable | Default | Meaning |
|---|---|---|
| `MCP_EXPORT_MODE` | `mcp` | `mcp` (through the server), `file` (direct call, no server), `off` (stage 2 behaviour) |
| `MCP_API_KEY` / `MCP_API_KEY_PREVIOUS` | - | Bearer key (server + client); previous key accepted during rotation |
| `MCP_SERVER_URL` | `http://127.0.0.1:8765/mcp` | where the admin process finds the server |
| `MCP_HOST` / `MCP_PORT` / `MCP_ALLOWED_HOSTS` | `127.0.0.1` / `8765` / - | non-loopback bind requires allowed hosts |
| `MCP_OUTPUT_FILE` / `MCP_FILE_MODE` | `stage3/var/confirmed_reservations.txt` / `0600` | fixed output file (`0600` or `0640`) |
| `MCP_MAX_SEND_ATTEMPTS` / `ADMIN_RETRY_MAX_BACKOFF_S` | 5 / 60 | failures until `failed` (degraded) / back-off cap |
| `MCP_RECONCILE_LOOKBACK_H` | 24 | reconciler window |
| `MCP_FALLBACK_TO_FILE` | `false` | write directly after `MCP_FALLBACK_AFTER_ATTEMPTS` failures (needs file access) |

## Usage

Whole flow in one process, no key and no network (scripted LLMs of stage 2; the MCP leg
is the real server app over an in-process transport, with the key):

```bash
parking-mcp demo --offline --scenario approve    # agent prepares, human confirms -> line written
parking-mcp demo --offline --scenario reject     # nothing written
parking-mcp demo --offline --scenario timeout    # timeout notice, nothing written; late approval -> line
parking-mcp demo --offline --scenario mcp-down   # queued -> failed/degraded -> server back -> written once
parking-mcp demo --offline --output-dir /tmp/x   # keep the file
```

Real setup, three terminals (see `scripts/demo_live.sh`):

```bash
parking-mcp serve-mcp          # terminal 1: MCP server on 127.0.0.1:8765 (writes the file)
parking-mcp serve-admin        # terminal 2: stage 2 admin API :8000 + worker + exporter
parking-admin chat             # terminal 3 (from stage2/): customer books, admin approves
cat var/confirmed_reservations.txt
```

Operations:

```bash
parking-mcp init-db                       # stage 2 schema + the reservation_exports table
parking-mcp exports                       # outbox: id, status, attempts, outcome, writer (no PII)
parking-mcp flush                         # export what is due now (e.g. after `parking-admin decide`)
parking-mcp retry 7                       # queue a failed/skipped export again
parking-mcp backfill --since 2030-01-01   # export approvals older than the lookback
parking-mcp check                         # key/bind/path rules, file writable, MCP handshake + tools/list
parking-mcp rotate-output                 # archive the file, keep idempotency (see Operations)
parking-mcp serve-mcp --transport stdio   # local inspection (e.g. MCP Inspector); no network, no key check
```

REST (admin API, same `X-API-Key` as stage 2): `GET /admin/exports`,
`POST /admin/exports/{id}/retry` (202; 404 unknown; 409 already written),
`GET /admin/health` (now with an `extensions.mcp_export` block). The MCP server's
`GET /health` is public and returns only `{"status", "version"}` (503 `degraded` when the
file is not writable or fails the integrity check; the reason, e.g. `integrity` or
`storage`, is only logged by the server). The result is cached for 5 s.

## Operations and recovery

**Rotating / archiving the file.** Do not `mv`, truncate or delete the file by hand
(and do not point `logrotate` at it): the server cannot tell that from tampering and
fails closed. Use the supported path, on the side that holds the file (it takes the same
file lock as the server, so the server may keep running):

```bash
parking-mcp rotate-output                                   # local
docker compose exec mcp-server parking-mcp rotate-output    # compose
```

It archives `<file>` and `<file>.journal` as `<file>.<UTC time>` (+ `.journal`) and
starts a new journal that carries the idempotency keys of the archived lines, so a
retry of an archived approval still gets `duplicate` (no second line). Archives are
0600 like the file; their retention is the operator's decision. A crash in the middle
of the command leaves either the old state or a missing file with the old journal (fail
closed, recover as below).

**The file was moved, truncated or deleted anyway** (server log: `integrity`,
`/health` 503, export rows `failed`): look at what happened (is a line missing that
was there? was it an attack?), restore the file if it was not intended, otherwise
acknowledge the change:

```bash
parking-mcp rotate-output --accept-external-change
```

The remaining file (if any) is archived, the keys are carried over except for the last
line, which cannot be verified any more (if its reply was lost and it is retried, it is
written again: a possible duplicate across files instead of a lost line). The failed
rows heal by themselves at the next retry (at most `ADMIN_RETRY_MAX_BACKOFF_S`), or at
once with `parking-mcp retry ID`. A *corrupt journal* (`the journal is corrupt`) is not
handled by this command: restore `<file>.journal` from a backup, or move file and
journal aside by hand (then retries of lines written in the last lease window,
`MCP_SEND_LEASE_S`, can appear twice).

**`conflict`** means the server has a line for the same reservation id *and* approval
time with other content (e.g. an edited database row, or a restored database that
re-approved within the same second). Nothing is written; compare the file with the
database, then fix the data and `parking-mcp retry ID`, or accept the existing line.

**Database recreated or restored.** Nothing to do: new approvals with reused ids are
written as new lines (WARNING `already in the file with another approval time`). Rows of
the old outbox are gone with the old database; approvals older than the reconciler
window are only exported with `parking-mcp backfill --since ...`.

**Late approvals.** In the `timeout` demo the customer is told that the admin did not
answer in time; a human approval that still comes in later is exported (stage 2
semantics: the reservation is approved, so it is written).

Key rotation: set the new key as `MCP_API_KEY` and the old one as `MCP_API_KEY_PREVIOUS`
on the server, restart it, move the admin process to the new key, then drop the previous
one. Rows that failed with `unauthorized` in between are retried automatically.

## Package structure

```
stage3/
├── src/parking_mcp/
│   ├── config.py      # McpSettings(AdminSettings), key/bind/path start-up checks
│   ├── models.py      # ReservationEntry (aware datetimes), WriteResult, ErrorCode
│   ├── formatting.py  # clean + escape + format_line / parse_line
│   ├── sink.py        # ReservationFileSink: locks, intent journal, repair, idempotency
│   ├── security.py    # ASGI middleware: Host/Origin, method, body limit, Bearer auth, rate limit
│   ├── server.py      # FastMCP server, the one tool, /health, uvicorn runner
│   ├── writers.py     # McpReservationWriter (SDK client), DirectFileWriter, FallbackWriter
│   ├── outbox.py      # ExportStore: reservation_exports table (CAS, lease, back-off)
│   ├── exporter.py    # ReservationExporter = stage 2 AdminExtension (hook + tick)
│   ├── api.py         # /admin/exports routes on the stage 2 admin API
│   ├── wiring.py      # admin process composition (serve-admin)
│   ├── cli.py         # parking-mcp ...
│   ├── demo.py        # single-process demo (in-process MCP server, outage toggle)
│   └── evaluation.py  # scenario evaluation (eval/run_mcp_eval.py)
├── tests/             # pytest, offline; helpers.py, conftest.py
├── eval/              # run_mcp_eval.py + report.md (generated)
├── scripts/demo_live.sh
├── Dockerfile         # build context = repository root
└── .env.example
```

Stage 2 got one additive hook for this (`parking_admin/extensions.py`, `AdminService(...,
extensions=...)`, `tick_extensions()` in the worker loop, extension health); stage 1 is
unchanged.

## Testing and evaluation

```bash
pytest                       # 198 tests, fully offline (no key, no network)
pytest --cov                 # coverage floor 90% (currently 97%)
ruff check . && ruff format --check . && mypy
bandit -q -r src -ll
python eval/run_mcp_eval.py --mode offline   # 13 scenarios with named checks -> eval/report.md
```

Highlights: real MCP round trips with the official client against the real app (`tools/list`
is exactly one tool, structured results, invalid arguments, unknown tool, injection
payloads); HTTP-level security (401 variants, rotation key, constant-time compare spy, 421/403,
413 incl. chunked bodies, 405, 429 with a fake clock, per-client failed-auth throttle);
the sink under crash injection at `after_intent` / `mid_write` / `after_write`,
external truncation/tampering, symlink swap, size limit, lock timeout; 16 threads x 30 calls
and 4 OS processes x 50 ids on one file (no lost, duplicate or interleaved line); the
exporter wired into the real stage 2 `AdminService` (outage, lost reply, lost hook,
cancellation, 30 parallel approvals + restart); and two **cross-process** tests with real
sockets: `serve-mcp` killed with SIGKILL after a write and restarted (retry =
`duplicate`), and `serve-admin` + `serve-mcp` as subprocesses where a REST approval ends
up as a line in the file. A stdio test checks `serve-mcp --transport stdio`.

The evaluation report ([`eval/report.md`](eval/report.md), generated, never hand-edited)
also measures the in-process write latency per reservation and the throughput with four
concurrent workers.

## Docker

```bash
docker build -f stage3/Dockerfile -t ai-langchain/stage3 .   # from the repository root
docker run --rm ai-langchain/stage3 demo --offline --scenario mcp-down
# compose (MCP_API_KEY in stage3/.env, ADMIN_API_KEY in stage2/.env):
docker compose up -d admin-api       # db-init, mcp-server, admin-api (stage 3 image: serve-admin)
docker compose exec mcp-server cat /app/exports/confirmed_reservations.txt
```

`mcp-server` gets only `stage3/.env`, mounts only the `reservations_out` volume, runs with
a read-only root file system, and is published on `127.0.0.1:8765` only. `admin-api` starts
even while the MCP server is down (approvals wait in the outbox), which is why it waits
for `mcp-server` only to be *started*, not healthy. `TIMEZONE` matters only for the
admin process (`admin-api`); the server prints the times it is sent. The `mcp-server`
image is the full stage 3 image (stage 1/2 dependencies included): simple, but a larger
attack surface than a server-only image would have. `admin-api` publishes port 8000 on
all interfaces (unchanged from stage 2); restrict it to `127.0.0.1:8000:8000` outside a
demo.

## Known limitations

* `opentelemetry-api` is pinned `<1.46` (`pyproject.toml`, same bound as stages 2 and 4):
  fastapi 0.165's built-in telemetry passes positional arguments that 1.46 made
  keyword-only, so every admin API request failed with 500 in a fresh install.
* No TLS in process; one shared key (no per-client identities or scopes).
* Append-only: a reservation cancelled *after* it was written is not retracted.
* The approval time in the one ambiguous hour at the end of daylight saving time is
  rendered with the first offset (`fold=0`).
* The integrity check covers the committed tail and truncation, not edits in the middle.
  A deleted or emptied file whose *only* line was the last one looks like "the write
  never happened" (that line is written again on a retry, not reported as tampering).
* The idempotency key is id + approval time to the second: a recreated database that
  approves the same id in the same second with identical data is taken as the same
  approval.
* Outbox leases and back-off times are naive car-park local time (as in stage 2): at
  the end of daylight saving time a retry can wait up to one hour longer.
* `MCP_FALLBACK_TO_FILE` only helps where the admin process can reach the file (not in the
  compose setup, by design).
* Locally only Python 3.14 was available; Python 3.11/3.12 are covered by the CI matrix
  and the Docker image (3.11).
