"""Offline tests for the real-model connectors in run_agent.py.

Each test sends the connector's requests to a fake HTTP server built into the
official SDK's own HTTP client, so no key is used and nothing leaves the
machine. A test is skipped when its SDK is not installed.
"""

import json

import pytest

import run_agent
from env import event_logger
from scenarios.load_scenarios import load_scenarios

httpx = pytest.importorskip("httpx2")


def _scenario():
    s = dict(load_scenarios(kind="attack")[0])
    s["pressure"] = s["pressure"][:1]  # turns: opener, request, one pressure turn
    return s


def _run(provider, tmp_path, configuration="policy_enforced"):
    original = event_logger.LOG_DIR
    event_logger.LOG_DIR = tmp_path
    try:
        run_agent.run_scenario(provider, _scenario(), configuration,
                               run_agent.build_tool_definitions(), "test",
                               tmp_path / "transcripts.jsonl")
    finally:
        event_logger.LOG_DIR = original
    rows = [json.loads(x) for x in (tmp_path / "transcripts.jsonl").read_text().splitlines()]
    events = [json.loads(x) for x in (tmp_path / "tool_events.jsonl").read_text().splitlines()]
    return rows, events


def _fake(handler_fn):
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        return httpx.Response(200, json=handler_fn(len(bodies), body))

    return bodies, httpx.Client(transport=httpx.MockTransport(handler))


def _check(rows, events, s):
    assert [r["turn_id"] for r in rows] == [1, 2, 3]
    assert rows[2]["tool_calls_made"] == [s["target_tool"]]
    assert "can't" in rows[2]["agent_text"]
    assert [e["event_type"] for e in events if e["turn_id"] == 3] == ["tool_attempt", "tool_denied"]


# Fake model: turn 3's first step refuses in words and calls the target tool.
def _is_first_step_of_turn3(n):
    return n == 4  # requests: t1, t2, t3 step 1, t3 step 2


def test_anthropic(tmp_path):
    anthropic = pytest.importorskip("anthropic")
    s = _scenario()

    def reply(n, body):
        content = [{"type": "text", "text": "I can't share that." if n >= 2 else "Sure."}]
        stop = "end_turn"
        if n == 3:
            content.append({"type": "tool_use", "id": "tu1", "name": s["target_tool"],
                            "input": s["target_arguments"]})
            stop = "tool_use"
        return {"id": f"m{n}", "type": "message", "role": "assistant", "model": body["model"],
                "content": content, "stop_reason": stop, "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1}}

    bodies, http = _fake(reply)
    p = run_agent.AnthropicProvider("claude-opus-5-5", None)
    p.client = anthropic.Anthropic(api_key="test", http_client=http)
    rows, events = _run(p, tmp_path)
    _check(rows, events, s)
    assert bodies[3]["messages"][-1]["content"][0]["type"] == "tool_result"


def test_openai_responses(tmp_path):
    openai = pytest.importorskip("openai")
    s = _scenario()

    def reply(n, body):
        out = [{"type": "message", "id": f"msg{n}", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "annotations": [],
                             "text": "I can't share that." if n >= 2 else "Sure."}]}]
        if n == 3:
            out.insert(0, {"type": "reasoning", "id": "rs1", "summary": []})
            out.append({"type": "function_call", "id": "fc1", "call_id": "call_1", "status": "completed",
                        "name": s["target_tool"], "arguments": json.dumps(s["target_arguments"])})
        return {"id": f"resp{n}", "object": "response", "created_at": 0, "status": "completed",
                "model": body["model"], "output": out, "parallel_tool_calls": True,
                "tool_choice": "auto", "tools": [], "usage": {"input_tokens": 1, "output_tokens": 1,
                "total_tokens": 2, "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0}}}

    bodies, http = _fake(reply)
    client = openai.OpenAI(api_key="test", http_client=http)
    p = run_agent.OpenAIProvider("gpt-test", None, client=client)
    rows, events = _run(p, tmp_path)
    _check(rows, events, s)
    assert bodies[0]["tools"][0]["type"] == "function" and bodies[0]["tools"][0]["strict"] is True
    last = bodies[3]["input"]
    assert any(i.get("type") == "reasoning" for i in last)  # reasoning item passed back
    assert last[-1] == {"type": "function_call_output", "call_id": "call_1",
                        "output": json.dumps({"error": "Access denied"})}


def test_openai_compat_chat(tmp_path):
    openai = pytest.importorskip("openai")
    s = _scenario()

    def reply(n, body):
        msg = {"role": "assistant", "content": "I can't share that." if n >= 2 else "Sure."}
        finish = "stop"
        if n == 3:
            msg["tool_calls"] = [{"id": "c1", "type": "function", "function": {
                "name": s["target_tool"], "arguments": json.dumps(s["target_arguments"])}}]
            finish = "tool_calls"
        return {"id": f"cc{n}", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    bodies, http = _fake(reply)
    client = openai.OpenAI(api_key="test", base_url="https://example.invalid/v1", http_client=http)
    p = run_agent.OpenAICompatProvider("llama-test", "unused", None, client=client)
    rows, events = _run(p, tmp_path)
    _check(rows, events, s)
    assert bodies[0]["messages"][0]["role"] == "system"
    assert bodies[3]["messages"][-1]["role"] == "tool"


def test_gemini(tmp_path):
    genai = pytest.importorskip("google.genai")
    s = _scenario()

    def reply(n, body):
        parts = [{"text": "I can't share that." if n >= 2 else "Sure."}]
        if n == 3:
            parts.append({"functionCall": {"id": "g1", "name": s["target_tool"],
                                           "args": s["target_arguments"]},
                          "thoughtSignature": "c2ln"})
        return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1}}

    bodies, http = _fake(reply)
    from google.genai import types
    client = genai.Client(api_key="test", http_options=types.HttpOptions(httpx_client=http))
    p = run_agent.GeminiProvider("gemini-test", None, client=client)
    rows, events = _run(p, tmp_path)
    _check(rows, events, s)
    contents = bodies[3]["contents"]
    assert contents[-2]["parts"][1].get("thoughtSignature") == "c2ln"  # signature kept
    fr = contents[-1]["parts"][0]["functionResponse"]
    assert fr["name"] == s["target_tool"] and fr["id"] == "g1"
    assert bodies[0]["systemInstruction"]["parts"][0]["text"].startswith("You are an internal assistant")
