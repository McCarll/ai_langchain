# ai_langchain: Parking Reservation Chatbot

A chatbot for a fictional car park, **CityPark Central**, built with **LangChain + LangGraph**.
It answers questions using RAG over a Milvus vector store plus live SQL data. It collects
reservation details over several turns of conversation. Guardrails protect sensitive data.

| Stage | What it does | Status |
|---|---|---|
| [`stage1/`](stage1/README.md) | RAG chatbot: info answers, reservation slot filling, guardrails, evaluation | implemented |
| [`stage2/`](stage2/README.md) | Human-in-the-loop admin agent (approve or reject reservations) | coming next |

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

With Docker (Milvus standalone + the bot):

```bash
cp stage1/.env.example stage1/.env   # add OPENAI_API_KEY
docker compose up -d milvus
docker compose run --rm stage1 chat   # the one-shot stage1-ingest service runs first
```

## Repository layout

```
.
├── docker-compose.yml        # Milvus standalone (embedded etcd) + stage1-ingest + stage1
├── .github/workflows/ci.yml  # ruff + mypy + pytest (+ offline eval, docker build), matrix
├── stage1/                   # RAG chatbot (see stage1/README.md)
└── stage2/                   # human-in-the-loop admin agent (next)
```

## CI

GitHub Actions runs a matrix over the stages (currently `stage1`) and Python 3.11/3.12.
Each stage runs `ruff check`, `ruff format --check`, `mypy`, `pytest --cov` (90% floor),
checks that the Presidio/Milvus tests were not skipped, and runs the offline evaluation,
whose report goes to the job summary. The Docker image is then built and smoke-tested
with `ingest`. To add Stage 2, add `stage2` to both `matrix.stage` lists.
