import io

import pytest

from parking_bot.chatbot import BotReply
from parking_bot.cli import build_parser, cmd_chat, cmd_ingest, main, run_repl
from tests.conftest import milvus_lite_available


def _scripted_input(lines):
    iterator = iter(lines)

    def read(_prompt: str) -> str:
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    return read


def _fake_ask(message: str, thread_id: str) -> BotReply:
    return BotReply(
        text=f"echo:{message}",
        intent="info",
        blocked=False,
        latency_s=0.01,
        retrieved_docs=[{"doc_id": "faq"}],
    )


def test_parser_subcommands():
    parser = build_parser()
    assert parser.parse_args(["ingest", "--rebuild"]).rebuild is True
    args = parser.parse_args(["chat", "--thread-id", "abc", "--debug", "--no-persist"])
    assert (args.thread_id, args.debug, args.no_persist) == ("abc", True, True)
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_repl_handles_commands_and_debug_output():
    out = io.StringIO()
    code = run_repl(
        _fake_ask,
        thread_id="t1",
        read=_scripted_input(["", "hello", "/debug", "prices?", "/new", "/quit", "never"]),
        out=out,
    )
    text = out.getvalue()
    assert code == 0
    assert "bot> echo:hello" in text
    assert "Debug on." in text and "docs=['faq']" in text
    assert "Started new conversation" in text
    assert "echo:never" not in text


def test_repl_survives_errors_and_eof():
    def broken(message, thread_id):
        raise RuntimeError("boom")

    out = io.StringIO()
    assert run_repl(broken, thread_id="t", read=_scripted_input(["hi"]), out=out) == 0
    assert "something went wrong (RuntimeError)" in out.getvalue()


def test_chat_without_api_key_reports_configuration_error(settings, capsys):
    assert main(["chat", "--no-persist"], settings=settings) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


@pytest.mark.milvus
@pytest.mark.skipif(not milvus_lite_available(), reason="Milvus Lite not installed")
def test_chat_warns_on_empty_knowledge_base_and_runs(settings, monkeypatch, capsys):
    from langchain_core.messages import AIMessage

    from parking_bot import llm as llm_module
    from parking_bot.graph.nodes import IntentDecision
    from tests.fakes import ScriptedChatModel

    fake = ScriptedChatModel(
        respond=lambda messages: AIMessage(content="Hello from the fake."),
        structured=lambda schema, messages: IntentDecision(intent="smalltalk"),
        calls=[],
    )
    monkeypatch.setattr(llm_module, "create_chat_model", lambda s: fake)
    code = cmd_chat(
        settings,
        thread_id="cli-t",
        debug=False,
        persist=True,
        read=_scripted_input(["hi", "/quit"]),
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "knowledge base is empty" in captured.err
    assert "bot> Hello from the fake." in captured.out


@pytest.mark.milvus
@pytest.mark.skipif(not milvus_lite_available(), reason="Milvus Lite not installed")
def test_ingest_command_is_idempotent(settings):
    first, second = io.StringIO(), io.StringIO()
    assert cmd_ingest(settings, rebuild=False, out=first) == 0
    assert cmd_ingest(settings, rebuild=False, out=second) == 0
    assert "31 spaces" in first.getvalue()
    # same number of chunks in the collection after the second run
    tail = lambda s: s.split("stale removed, ")[1]  # noqa: E731
    assert tail(first.getvalue()) == tail(second.getvalue())
    assert "1 private document(s) skipped" in second.getvalue()
