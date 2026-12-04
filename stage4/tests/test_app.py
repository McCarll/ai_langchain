import pytest
from fastapi.testclient import TestClient

from parking_pipeline.app import ThreadRateLimiter, create_pipeline_app
from parking_pipeline.sessions import ThreadTokens, thread_secret
from tests.conftest import ADMIN_KEY, CHAT_KEY

CHAT = {"X-Chat-Key": CHAT_KEY}
ADMIN = {"X-API-Key": ADMIN_KEY}


@pytest.fixture
def client(env):
    with TestClient(create_pipeline_app(env.runtime, env.settings, start_background=False)) as c:
        yield c


def token(client, label: str = "t1") -> str:
    """A server-issued conversation token (deterministic per label within one app)."""
    return client.app.state.thread_tokens.token_for(label)


def chat(client, text, thread="t1", headers=CHAT):
    return client.post(
        "/chat", json={"thread_id": token(client, thread), "message": text}, headers=headers
    )


def test_chat_requires_the_chat_key(client):
    assert chat(client, "hello", headers={}).status_code == 401
    assert chat(client, "hello", headers={"X-Chat-Key": "wrong-key-0123456789"}).status_code == 401
    assert chat(client, "hello", headers=ADMIN).status_code == 401  # admin key is not a chat key
    assert client.get(f"/chat/{token(client)}/notices").status_code == 401
    assert client.post("/chat/sessions").status_code == 401
    assert client.get("/admin/pipeline/health", headers=CHAT).status_code == 401


def test_validation(client, env):
    def raw(thread_id):
        return client.post("/chat", json={"thread_id": thread_id, "message": "hi"}, headers=CHAT)

    assert raw("bad id!").status_code == 422
    assert raw("t1").status_code == 422  # client-chosen ids are not accepted any more
    assert chat(client, "").status_code == 422
    too_long = "x" * (env.settings.pipeline_chat_max_message_chars + 1)
    assert chat(client, too_long).status_code == 422
    assert client.get("/chat/bad%20id/notices", headers=CHAT).status_code == 422


def test_conversations_are_server_issued_and_unforgeable(client, env):
    started = client.post("/chat/sessions", headers=CHAT)
    assert started.status_code == 201
    issued = started.json()["thread_id"]
    first = client.post("/chat", json={"thread_id": issued, "message": "hello"}, headers=CHAT)
    assert first.status_code == 200 and first.json()["thread_id"] == issued
    fresh = client.post("/chat", json={"message": "hello"}, headers=CHAT).json()["thread_id"]
    assert fresh != issued and client.app.state.thread_tokens.verify(fresh)
    thread_id, _, tag = issued.partition(".")
    forged = f"{thread_id}.{'A' * 22 if tag != 'A' * 22 else 'B' * 22}"
    for bad in (forged, f"{'x' * 22}.{tag}"):
        assert (
            client.post("/chat", json={"thread_id": bad, "message": "hi"}, headers=CHAT).status_code
            == 403
        )
        assert client.get(f"/chat/{bad}/notices", headers=CHAT).status_code == 403
    # a token signed with another secret (e.g. the chat key, which customers hold)
    other = ThreadTokens(CHAT_KEY.encode()).mint()[0]
    assert client.get(f"/chat/{other}/notices", headers=CHAT).status_code == 403


def test_one_customer_cannot_read_or_consume_anothers_notice(client, env):
    customer = env.customer(0)
    victim = client.post("/chat/sessions", headers=CHAT).json()["thread_id"]
    for text in customer.booking_turns():
        body = client.post(
            "/chat", json={"thread_id": victim, "message": text}, headers=CHAT
        ).json()
    rid = body["reservation_id"]
    client.post(f"/admin/reservations/{rid}/decision", json={"decision": "approve"}, headers=ADMIN)
    internal = victim.partition(".")[0]
    # the attacker knows the chat key and even the victim's internal id, not the tag
    for guess in (internal, f"{internal}.{'A' * 22}"):
        response = client.get(f"/chat/{guess}/notices", headers=CHAT)
        assert response.status_code in (403, 422) and "Anna" not in response.text
    notices = client.get(f"/chat/{victim}/notices", headers=CHAT).json()["notices"]
    assert len(notices) == 1 and "APPROVED" in notices[0]  # still there for the owner


def test_thread_secret_is_never_the_chat_key(env):
    from parking_bot.llm import ConfigurationError
    from pydantic import SecretStr

    derived = thread_secret(env.settings)
    assert derived not in (CHAT_KEY.encode(), ADMIN_KEY.encode())
    explicit = env.settings.model_copy(
        update={"pipeline_thread_secret": SecretStr("another-secret-0123456789")}
    )
    assert thread_secret(explicit) == b"another-secret-0123456789"
    for bad in (CHAT_KEY, "short"):
        with pytest.raises(ConfigurationError):
            thread_secret(
                env.settings.model_copy(update={"pipeline_thread_secret": SecretStr(bad)})
            )
    with pytest.raises(ConfigurationError):
        thread_secret(env.settings.model_copy(update={"admin_api_key": None}))
    with pytest.raises(ValueError):
        ThreadTokens(b"")
    tokens = ThreadTokens(derived)
    assert tokens.verify("no-dot") is None and tokens.verify("a.b") is None
    assert tokens.verify("bad id." + "A" * 22) is None
    with pytest.raises(ValueError):
        tokens.token_for("bad id")


def test_new_conversations_and_all_requests_are_rate_limited(env):
    settings = env.settings.model_copy(
        update={"pipeline_chat_sessions_per_min": 2, "pipeline_chat_global_rate_per_min": 5}
    )
    with TestClient(create_pipeline_app(env.runtime, settings, start_background=False)) as c:
        codes = [c.post("/chat/sessions", headers=CHAT).status_code for _ in range(3)]
        assert codes == [201, 201, 429]
        assert c.post("/chat", json={"message": "hi"}, headers=CHAT).status_code == 429
        # 4 requests so far count against the global budget of 5
        assert chat(c, "hello").status_code == 200
        assert chat(c, "hello", thread="other").status_code == 429  # global, any thread


def test_body_size_limit_before_parsing(client, env):
    limit = env.settings.pipeline_max_body_bytes
    big = b'{"message": "' + b"x" * (limit + 10) + b'"}'
    response = client.post(
        "/chat", content=big, headers={**CHAT, "Content-Type": "application/json"}
    )
    assert response.status_code == 413

    def chunks():
        yield b'{"message": "'
        for _ in range(limit // 1000 + 2):
            yield b"x" * 1000
        yield b'"}'

    chunked = client.post(
        "/chat", content=chunks(), headers={**CHAT, "Content-Type": "application/json"}
    )
    assert chunked.status_code == 413
    assert chat(client, "hello").status_code == 200  # normal bodies are unaffected


def test_docs_are_off_by_default_and_schema_needs_the_key(client, env):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
    assert client.get("/admin/pipeline/openapi.json").status_code == 401
    schema = client.get("/admin/pipeline/openapi.json", headers=ADMIN).json()
    assert "/chat" in schema["paths"] and "/chat/sessions" in schema["paths"]
    on = env.settings.model_copy(update={"pipeline_api_docs": True})
    with TestClient(create_pipeline_app(env.runtime, on, start_background=False)) as c:
        assert c.get("/docs").status_code == 200 and c.get("/openapi.json").status_code == 200


def test_booking_over_http_and_notice_once(client, env):
    customer = env.customer(0)
    for text in customer.booking_turns():
        response = chat(client, text, thread=customer.thread_id)
        assert response.status_code == 200
    conversation = token(client, customer.thread_id)
    body = response.json()
    assert body["awaiting_admin"] and body["reservation_id"] and body["latency_ms"] >= 0
    rid = body["reservation_id"]
    decision = client.post(
        f"/admin/reservations/{rid}/decision", json={"decision": "approve"}, headers=ADMIN
    )
    assert decision.status_code == 200 and decision.json()["applied"]
    notices = client.get(f"/chat/{conversation}/notices", headers=CHAT).json()["notices"]
    assert len(notices) == 1 and "APPROVED" in notices[0]
    assert client.get(f"/chat/{conversation}/notices", headers=CHAT).json()["notices"] == []
    trace = client.get(f"/admin/pipeline/trace/{rid}", headers=ADMIN).json()
    assert trace["stage"] == "recorded" and trace["recorded_by"] == "graph"
    assert "Anna" not in str(trace)
    assert client.get("/admin/pipeline/trace/999", headers=ADMIN).status_code == 404
    traces = client.get("/admin/pipeline/traces?limit=5", headers=ADMIN).json()
    assert [t["reservation_id"] for t in traces] == [rid]


def test_health_public_minimal_and_keyed_details(client):
    public = client.get("/pipeline/health").json()
    assert public["status"] == "ok" and set(public) == {"status", "version"}
    wrong = client.get("/pipeline/health", headers={"X-API-Key": "wrong-key-0123456789"})
    assert set(wrong.json()) == {"status", "version"}
    keyed = client.get("/pipeline/health", headers=ADMIN).json()
    assert set(keyed) == {"status", "components", "version"}
    assert client.get("/health").json()["status"] == "ok"  # stage 2 liveness stays
    details = client.get("/admin/pipeline/health", headers=ADMIN).json()
    assert "nodes" in details and "admin" in details and "exports" in details


def test_graph_and_stage_routes_are_mounted(client):
    mermaid = client.get("/admin/pipeline/graph", headers=ADMIN)
    assert mermaid.status_code == 200 and "record_reservation" in mermaid.text
    assert "guard_input" in client.get("/admin/pipeline/graph?xray=true", headers=ADMIN).text
    paths = {route.path for route in client.app.routes}
    assert {"/admin/reservations/pending", "/admin/exports", "/chat", "/admin/reply"} <= paths
    assert client.get("/admin/exports", headers=ADMIN).status_code == 200


def test_generic_error_bodies(client, env, monkeypatch):
    import sqlite3

    def broken(*args, **kwargs):
        raise RuntimeError("John Smith AB-123 secret detail")

    monkeypatch.setattr(env.runtime.bot, "ask", broken)
    response = chat(client, "hello")
    assert response.status_code == 502 and "John" not in response.text

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(env.runtime.bot, "ask", locked)
    assert chat(client, "hello").status_code == 503
    monkeypatch.setattr(env.runtime.bot, "collect_notices", broken)
    assert client.get(f"/chat/{token(client)}/notices", headers=CHAT).status_code == 502


def test_rate_limit_per_thread(env):
    settings = env.settings.model_copy(update={"pipeline_chat_rate_per_min": 2})
    with TestClient(create_pipeline_app(env.runtime, settings, start_background=False)) as c:
        assert [chat(c, "hello").status_code for _ in range(3)] == [200, 200, 429]
        assert chat(c, "hello", thread="other").status_code == 200


def test_limiter_window_and_memory_bound():
    now = [0.0]
    limiter = ThreadRateLimiter(1, clock=lambda: now[0])
    assert limiter.allow("a") and not limiter.allow("a")
    now[0] = 61.0
    assert limiter.allow("a")
    bounded = ThreadRateLimiter(5, max_keys=3, clock=lambda: now[0])
    assert all(bounded.allow(k) for k in "abc")
    assert not bounded.allow("d")  # full of keys active in this minute: fail closed
    assert bounded.allow("a")  # known keys keep their own budget
    now[0] = 200.0  # all idle now: pruned on the next new key
    assert bounded.allow("d") and len(bounded) == 1


def test_background_threads_start_and_stop(env):
    app = create_pipeline_app(env.runtime, env.settings, start_background=True)
    with TestClient(app) as client:
        components = client.get("/pipeline/health", headers=ADMIN).json()["components"]
        assert components["worker"] == "ok" and components["resumer"] == "ok"
    assert not env.runtime.resumer.running


def test_weak_keys_refused(env):
    from parking_bot.llm import ConfigurationError
    from pydantic import SecretStr

    settings = env.settings.model_copy(update={"pipeline_chat_key": SecretStr(ADMIN_KEY)})
    with pytest.raises(ConfigurationError):
        create_pipeline_app(env.runtime, settings, start_background=False)


def test_notice_polls_have_their_own_per_thread_limit(env):
    settings = env.settings.model_copy(update={"pipeline_chat_rate_per_min": 2})
    with TestClient(create_pipeline_app(env.runtime, settings, start_background=False)) as c:
        url = f"/chat/{token(c)}/notices"
        assert [c.get(url, headers=CHAT).status_code for _ in range(3)] == [200, 200, 429]
        assert chat(c, "hello").status_code == 200  # messages are counted separately


def test_body_size_limit_middleware_on_raw_asgi():
    import asyncio

    from parking_pipeline.app import BodySizeLimit

    async def reader(scope, receive, send):  # an app that reads the body itself
        while (await receive()).get("more_body"):
            pass
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    def run(headers, chunks):
        sent: list[dict] = []
        queue = [{"type": "http.request", "body": c, "more_body": True} for c in chunks]
        queue.append({"type": "http.request", "body": b"", "more_body": False})

        async def receive():
            return queue.pop(0) if queue else {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": "/x", "headers": headers}
        asyncio.run(BodySizeLimit(reader, max_bytes=10)(scope, receive, send))
        return sent[0]["status"]

    assert run([(b"content-length", b"abc")], []) == 413  # unparsable length
    assert run([], [b"x" * 6, b"x" * 6]) == 413  # chunked, counted while read
    assert run([], [b"x" * 6]) == 200

    async def lifespan_app(scope, receive, send):
        lifespan_app.called = True

    asyncio.run(BodySizeLimit(lifespan_app, max_bytes=1)({"type": "lifespan"}, None, None))
    assert lifespan_app.called
