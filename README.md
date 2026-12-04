# ai_langchain: Parking Reservation Chatbot

A chatbot for a fictional car park, **CityPark Central**, built with **LangChain + LangGraph**.
It answers questions using RAG over a Milvus vector store plus live SQL data. It collects
reservation details over several turns of conversation. Guardrails protect sensitive data.

| Stage | What it does | Status |
|---|---|---|
| [`stage1/`](stage1/README.md) | RAG chatbot: info answers, reservation slot filling, guardrails, evaluation | implemented |
| [`stage2/`](stage2/README.md) | Human-in-the-loop admin agent: a second LangChain agent, admin REST API, console/Telegram notifier, LangGraph `interrupt()` / `Command(resume=...)` | implemented |
| [`stage3/`](stage3/README.md) | Approved reservations written to a text file by a secured MCP server (official MCP Python SDK, streamable HTTP, Bearer key, idempotent journal, outbox + retries) | implemented |
| [`stage4/`](stage4/README.md) | One LangGraph for the whole pipeline: chat (stage 1 subgraph) -> admin approval (interrupt) -> MCP recording node; orchestrator API, resumer, traces, load tests | implemented |

Presentations (5 slides each, with speaker notes in the .pptx): Stage 1 [pptx](stage1/docs/CityPark_Presentation.pptx) / [pdf](stage1/docs/CityPark_Presentation.pdf); Stage 2 [pptx](stage2/docs/CityPark_Stage2_Presentation.pptx) / [pdf](stage2/docs/CityPark_Stage2_Presentation.pdf); Stage 3 [pptx](stage3/docs/CityPark_Stage3_Presentation.pptx) / [pdf](stage3/docs/CityPark_Stage3_Presentation.pdf); Stage 4 [pptx](stage4/docs/CityPark_Stage4_Presentation.pptx) / [pdf](stage4/docs/CityPark_Stage4_Presentation.pdf).

## Architecture (Stage 1)

```mermaid
flowchart LR
    U([User / CLI]) --> S[ParkingChatbot.ask<br/>redact card numbers]
    S --> GI

    subgraph LG[LangGraph StateGraph · SQLite checkpointer per thread_id]
        GI[guard_input<br/>injection & exfiltration rules<br/>+ optional LLM judge] -->|blocked| R[[refusal]]
        GI -->|ok| CI{classify_intent<br/>structured output}
        CI -->|info| RT[retrieve<br/>top-k, sensitivity = public]
        RT --> IA[info_agent<br/>LLM + tools]
        IA <-->|tool calls| TN[info_tools<br/>prices · hours · availability · estimate]
        CI -->|reservation| RS[reservation<br/>extract → validate → summary → confirm]
        CI -->|smalltalk| ST[smalltalk]
        IA --> GO[guard_output<br/>Presidio PII masking]
        RS --> GO
        ST --> GO
    end

    RT -.-> MV[(Milvus<br/>static docs)]
    TN -.-> SQL[(SQLite<br/>spaces · prices · hours · reservations)]
    RS -.-> SQL
    GO --> U
    R --> U
```

* **Static knowledge** (general info, location, rules, booking process, FAQ, payment, EV
  charging, accessibility, plus one *private* staff-notes document) is stored as Markdown.
  It is chunked, embedded and **upserted idempotently into Milvus** (Milvus Lite file for
  local development and CI; Milvus standalone in Docker Compose).
* **Dynamic data** (spaces, prices, opening hours, reservations) lives in **SQL
  (SQLAlchemy, SQLite)**. The LLM reads it only through narrow tools that never return
  other customers' personal data.
* **Guardrails** work at three levels:
  1. Data: the private document is never embedded, and retrieval only returns chunks
     tagged `public` (fail-closed), filtered in Milvus and checked again in-process.
  2. Input: prompt-injection and data-exfiltration rules, plus an optional LLM judge
     (the rules alone catch only a third of held-out paraphrased attacks; with the judge,
     all of them). Card numbers, IBANs and SSNs are redacted before they are stored.
  3. Output: **Microsoft Presidio** (spaCy NER) with custom car-plate and access-code
     recognizers masks PII. The current user's own name and plate are not masked.
* **Evaluation** (`stage1/eval`) reports Recall@K, Precision@K, hit rate and MRR,
  guardrail recall, precision and false-positive rates on a dev set and a held-out set,
  output masking recall, and p50/p95 latency. Against OpenAI it also reports answer
  accuracy, tool-call correctness, intent accuracy, multi-turn booking scenarios, LLM
  latency and token usage (`stage1/eval/report_openai.md`).

## Human in the loop (Stage 2)

When the customer confirms a booking, Stage 1 stores it as `pending`. Stage 2 wraps the
unchanged Stage 1 graph as a subgraph. It queues the request for the administrator and
pauses the conversation with `interrupt()`. The admin process sends the request to a
notifier. The administrator answers through the REST API, Telegram or the CLI: with a
button or an explicit command (`approve 7`), or in free text to the admin agent, a
tool-calling LangChain agent that looks requests up and *prepares* a decision that the
administrator then confirms (`confirm 7`). The decision is stored atomically. The chat process then resumes the same thread with
`Command(resume=...)` and tells the customer. The two processes share only the SQL
database.

```mermaid
sequenceDiagram
    actor U as Customer
    participant C as Chat process (agent 1)
    participant DB as Shared SQLite
    participant W as Admin API + worker
    participant AG as Admin agent (agent 2)
    actor A as Administrator
    U->>C: details ... "yes"
    C->>DB: pending reservation + escalation (outbox)
    Note over C: interrupt() - thread paused
    W->>DB: dispatch queued request
    W->>AG: compose request (template)
    W->>A: console / Telegram message
    A->>W: approve / reject (REST, button, command)
    A->>AG: free text ("reject the second one, full")
    AG->>A: tool calls -> "prepared, reply confirm 7"
    A->>W: confirm 7
    W->>DB: atomic decision
    C->>DB: sync() sees the decision
    Note over C: Command(resume=...) - same thread_id
    C->>U: "Good news, John! ... APPROVED"
```

```bash
cd stage2
pip install -e "../stage1[nlp]" && pip install -e ".[dev]"   # stage 1 is a dependency, not a copy
parking-admin demo --offline --scenario approve              # whole flow in one process, no key
export ADMIN_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
parking-admin serve                                          # terminal 1: http://127.0.0.1:8000/docs
parking-admin chat                                           # terminal 2: book, then approve in terminal 3
```

## Confirmed reservations via MCP (Stage 3)

After an approval, a stage 2 extension queues the reservation in an outbox (same database);
the admin worker sends it with the official MCP client to a separate **MCP server**
(`parking-mcp serve-mcp`, FastMCP over streamable HTTP behind Host/Origin, body-size, Bearer
key and rate-limit middleware). Its only tool, `record_confirmed_reservation`, cleans and
escapes the fields and appends exactly one line per reservation id:

```
John Smith | AB-123-CD | 2030-01-08 09:00 - 2030-01-08 17:00 | 2030-01-07 10:05:12+01:00
```

```mermaid
flowchart LR
    A[Admin agent + human<br/>confirm 7] --> D[AdminService.decide<br/>commit]
    D -->|extension hook| O[(reservation_exports<br/>outbox)]
    W[worker tick<br/>reconcile + leased claim] --> O
    W -->|MCP tools/call<br/>Bearer key| M[MCP server<br/>one tool, no path arg]
    M --> J[intent journal<br/>fsync + file lock]
    J --> F[(confirmed_reservations.txt)]
```

The LLM never writes: the export runs only for human-recorded decisions. Delivery is at
least once (outbox, leases, capped back-off, `/health` degraded on persistent failure), the
effect exactly once (journal keyed by reservation id; retries answer `duplicate`).

```bash
cd stage3
pip install -e "../stage1[nlp]" && pip install -e ../stage2 && pip install -e ".[dev]"
parking-mcp demo --offline --scenario approve     # or reject | timeout | mcp-down; no key needed
parking-mcp serve-mcp                             # terminal 1 (MCP_API_KEY in stage3/.env)
parking-mcp serve-admin                           # terminal 2 (stage 2 admin API + exporter)
```

## One LangGraph for the whole pipeline (Stage 4)

Stage 4 orchestrates everything in a single graph, run by one orchestrator process
(`parking-pipeline serve`: customer chat API + admin API + worker + resumer + MCP client):

```mermaid
flowchart LR
    C([customer<br/>POST /chat]) --> CH
    subgraph G[pipeline graph · SqliteSaver]
        CH[chat<br/>stage 1 graph as subgraph] -->|new confirmed booking| Q[queue_for_admin<br/>escalation outbox]
        CH -->|otherwise| E1((END))
        Q --> AW[await_admin<br/>interrupt]
        AW -->|approved| RR[record_reservation<br/>outbox claim + MCP write]
        AW -->|rejected / timeout / detached| E2((END))
        RR -->|written / duplicate| E3((END))
        RR -->|MCP unreachable| DR[defer_recording] --> E4((END))
    end
    A([admin agent + human<br/>REST / Telegram]) -->|decide CAS| DB[(SQLite)]
    DB -->|resumer: decided| AW
    RR --> M[MCP server] --> F[(confirmed_reservations.txt)]
```

The recording node uses the stage 3 outbox row and lease, so the graph and the worker can
never both write a reservation; the MCP journal turns a retried write into `duplicate`.
A load harness (`stage4/eval/run_load_test.py`) measures the chatbot, the administrator
confirmation (CAS races), MCP recording (in process, real HTTP, outage) and N customers end
to end, and checks integrity invariants ([report](stage4/eval/load_report.md)).

```bash
cd stage4
pip install -e "../stage1[nlp]" && pip install -e ../stage2 && pip install -e ../stage3 && pip install -e ".[dev]"
parking-pipeline demo --offline --scenario approve   # or reject | timeout | mcp-down | restart | duplicate
python eval/run_load_test.py --profile smoke         # offline load test, < 30 s
parking-pipeline serve                               # needs the OpenAI key + 3 distinct keys (see stage4/README.md)
parking-pipeline chat                                # customer REPL (HTTP client of serve)
```

## Quick start

```bash
cd stage1
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,nlp]"
cp .env.example .env            # add OPENAI_API_KEY

python -m parking_bot.cli ingest   # SQL schema + seed, docs -> Milvus Lite (idempotent)
python -m parking_bot.cli chat --debug
pytest                             # fully offline (fake LLM, hashing embeddings)
```

With Docker (Milvus standalone + the bots):

```bash
cp stage1/.env.example stage1/.env   # add OPENAI_API_KEY
docker compose up -d milvus
docker compose run --rm stage1 chat   # the one-shot stage1-ingest service runs first

cp stage2/.env.example stage2/.env   # set ADMIN_API_KEY (>= 16 random characters)
cp stage3/.env.example stage3/.env   # set MCP_API_KEY (>= 32 random characters)
docker compose up -d admin-api        # db-init + mcp-server + admin API on :8000 (requests appear in its log)
docker compose run --rm hitl-chat     # stage 2 customer chat that waits for the administrator
docker compose exec mcp-server cat /app/exports/confirmed_reservations.txt

cp stage4/.env.example stage4/.env   # set PIPELINE_CHAT_KEY (>= 16 random characters, distinct)
docker compose up -d orchestrator     # stage 4: the whole pipeline on :8080 (pipeline-init + mcp-server first)
docker compose run --rm chat          # customer REPL against the orchestrator
```

## Repository layout

```
.
├── docker-compose.yml        # Milvus + stage1-ingest + stage1 + db-init + mcp-server + admin-api + hitl-chat
│                             #   + pipeline-init + orchestrator + chat (stage 4)
├── .dockerignore             # for stage2/3/4 Dockerfiles (build context = repository root)
├── .github/workflows/ci.yml  # ruff + mypy + pytest (+ offline eval/demo, docker build), matrix
├── stage1/                   # RAG chatbot (see stage1/README.md)
├── stage2/                   # human-in-the-loop admin agent (see stage2/README.md)
├── stage3/                   # MCP server for confirmed reservations (see stage3/README.md)
└── stage4/                   # one LangGraph orchestrating stages 1-3 (see stage4/README.md)
```

## CI

GitHub Actions runs a matrix over `stage1` to `stage4` and Python 3.11/3.12. Each stage
runs `ruff check`, `ruff format --check`, `mypy` and `pytest --cov` (90% floor).

* Stage 1 also checks that the Presidio/Milvus tests were not skipped and runs the
  offline evaluation.
* Stage 2 installs `../stage1[nlp]` first. Its tests include a cross-process end-to-end
  test (chat process, `parking-admin serve` process, restarted chat process). It then
  runs the three offline demo scenarios and the offline HITL evaluation.

* Stage 3 installs `../stage1[nlp]` and `../stage2` first. Its tests include real MCP
  round trips, cross-process tests with real sockets (`serve-mcp` killed and restarted,
  `serve-admin` + `serve-mcp` end to end) and multi-process file writers. It then runs the
  four offline demo scenarios, the offline MCP evaluation, a `serve-mcp` smoke test
  (`/health` ok, unauthenticated `POST /mcp` = 401) and `bandit`.
* Stage 4 installs stages 1-3 first. Its tests include integration scenarios through the
  real pipeline graph and a cross-process test (`serve --offline` + `serve-mcp`, kill -9
  and restart of the orchestrator). It then runs the six offline demo scenarios, the
  offline pipeline evaluation, the smoke load test (fails on an invariant violation) and
  `bandit`.

The evaluation reports go to the job summary. The Docker images are then built and
smoke-tested (stage 1 with `ingest`, stage 2 with `demo --offline`, stages 3 and 4 with
`demo --offline --scenario mcp-down`); the job also validates `docker compose config` and
checks `/health` of running `serve` (stage 2), `serve-mcp` (stage 3, plus 401 without
the key) and `parking-pipeline serve --offline` (stage 4, plus 401/200 on `/chat`, 403 for
a forged conversation token, 404 for `/docs`)
containers. The workflow has not been run on GitHub for stage 4 yet.
