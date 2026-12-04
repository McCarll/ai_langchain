#!/usr/bin/env bash
# Prints the commands of the live three-terminal demo (it does not start anything itself).
set -euo pipefail
cat <<'TXT'
Live MCP export demo (real OpenAI model for the chat; set OPENAI_API_KEY in stage1/.env)
Keys in stage3/.env (or exported in every terminal):
  ADMIN_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
  MCP_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(48))')

Terminal 1 - MCP server (the only process that writes the file):
  cd stage3 && source .venv/bin/activate && parking-mcp serve-mcp

Terminal 2 - admin side (stage 2 API + worker + exporter):
  cd stage3 && parking-mcp serve-admin          # http://127.0.0.1:8000/docs

Terminal 3 - customer chat (stage 2, unchanged):
  cd stage2 && parking-admin chat --debug
  you> I'd like to book a parking space
  you> John Smith
  you> car AB-123-CD, tomorrow from 9 to 17
  you> yes                     -> "[waiting for the administrator: request #N]"

Terminal 4 - administrator:
  curl -X POST -H "X-API-Key: $ADMIN_API_KEY" -H 'content-type: application/json' \
       -d '{"decision":"approve"}' localhost:8000/admin/reservations/N/decision
  cat stage3/var/confirmed_reservations.txt      # within ADMIN_SWEEP_INTERVAL_S
  curl -H "X-API-Key: $ADMIN_API_KEY" localhost:8000/admin/exports
  curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:8765/mcp    # 401 without the key

Outage: stop terminal 1, approve another request, watch `parking-mcp exports`
(queued -> failed, /health degraded), start terminal 1 again -> written once.
TXT
