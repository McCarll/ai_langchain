#!/usr/bin/env bash
# Prints the commands of the live two-terminal demo (it does not start anything itself).
set -euo pipefail
cat <<'TXT'
Live human-in-the-loop demo (real OpenAI model; set OPENAI_API_KEY in stage1/.env)

Terminal 1 - admin side (API + worker; approval requests are printed here):
  cd stage1 && source .venv/bin/activate && python -m parking_bot.cli ingest   # once
  cd ../stage2 && export ADMIN_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
  parking-admin serve      # (export the same ADMIN_API_KEY in terminal 3)
  # Swagger UI: http://127.0.0.1:8000/docs

Terminal 2 - customer chat:
  cd stage2 && parking-admin chat --debug
  you> I'd like to book a parking space
  you> John Smith
  you> car AB-123-CD, tomorrow from 9 to 17
  you> yes                     -> "[waiting for the administrator: request #N]"

Terminal 3 - administrator (free text goes to the admin agent, which can only prepare):
  curl -X POST -H "X-API-Key: $ADMIN_API_KEY" -H 'content-type: application/json' \
       -d '{"text":"what is waiting for me?"}' localhost:8000/admin/reply
  curl -X POST -H "X-API-Key: $ADMIN_API_KEY" -H 'content-type: application/json' \
       -d '{"text":"approve request N"}'   # N = the id of YOUR booking from the list (demo bookings are seeded too) localhost:8000/admin/reply
  curl -X POST -H "X-API-Key: $ADMIN_API_KEY" -H 'content-type: application/json' \
       -d '{"text":"confirm N"}' localhost:8000/admin/reply
  # explicit REST decision instead:
  curl -H "X-API-Key: $ADMIN_API_KEY" localhost:8000/admin/reservations/pending
  curl -X POST -H "X-API-Key: $ADMIN_API_KEY" -H 'content-type: application/json' \
       -d '{"decision":"approve"}' localhost:8000/admin/reservations/N/decision
  # or without the API:  parking-admin decide N reject --reason "full that day"

Terminal 2 then prints:  [admin] Good news, John! ... has been APPROVED by the administrator.
TXT
