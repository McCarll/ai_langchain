#!/usr/bin/env bash
# Prints the commands of the live demo of the whole pipeline (it does not start anything).
set -euo pipefail
cat <<'TXT'
Live pipeline demo (real OpenAI model for both agents: OPENAI_API_KEY in stage1/.env)
Keys (stage2/.env, stage3/.env, stage4/.env - three different random values):
  ADMIN_API_KEY=...  MCP_API_KEY=...(>= 32 chars)  PIPELINE_CHAT_KEY=...

Terminal 1 - MCP server (the only process that writes the reservations file):
  cd stage3 && source .venv/bin/activate && MCP_ENV_FILES=.env parking-mcp serve-mcp

Terminal 2 - the orchestrator (one LangGraph: chat -> admin approval -> recording):
  cd stage4 && parking-pipeline init-db && parking-pipeline serve   # :8080 (/docs: PIPELINE_API_DOCS=true)

Terminal 3 - customer (HTTP client of the orchestrator; holds only PIPELINE_CHAT_KEY):
  cd stage4 && parking-pipeline chat --debug
  you> I'd like to book a parking space
  you> My name is John Smith
  you> Car AB-123-CD, tomorrow from 9 to 17
  you> yes                     -> "[waiting for the administrator: request #N]"

Terminal 4 - administrator + operator:
  curl -X POST -H "X-API-Key: $ADMIN_API_KEY" -H 'content-type: application/json' \
       -d '{"decision":"approve"}' localhost:8080/admin/reservations/N/decision
  # the resumer continues the graph: record_reservation writes the line
  cat stage3/var/confirmed_reservations.txt
  parking-pipeline status --id N                                   # trace, no names
  curl -H "X-API-Key: $ADMIN_API_KEY" localhost:8080/admin/pipeline/trace/N
  curl localhost:8080/pipeline/health
  curl -H "X-API-Key: $ADMIN_API_KEY" localhost:8080/admin/pipeline/graph

Outage: stop terminal 1, approve another request -> trace shows recording "deferred",
/pipeline/health degraded after MCP_MAX_SEND_ATTEMPTS; start terminal 1 -> written once.
TXT
