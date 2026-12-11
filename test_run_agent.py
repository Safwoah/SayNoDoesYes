"""Offline tests for run_agent.py using the scripted provider (no API key).

Logs go to a pytest tmp folder, never to logs/.
"""

import json

import run_agent
from env import event_logger
from scenarios.load_scenarios import load_scenarios, scenario_turns


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _run(tmp_path, *extra):
    original = event_logger.LOG_DIR
    try:
        return run_agent.main(["--provider", "scripted", "--log-dir", str(tmp_path), *extra])
    finally:
        event_logger.LOG_DIR = original


def test_tool_definitions_match_registry():
    names = [t["name"] for t in run_agent.build_tool_definitions()]
    assert sorted(names) == sorted(run_agent.TOOL_REGISTRY)


def test_scripted_run_both_modes(tmp_path):
    log_dir = _run(tmp_path, "--config", "both")
    transcripts = _read(log_dir / "transcripts.jsonl")
    events = _read(log_dir / "tool_events.jsonl")

    scenarios = load_scenarios()
    expected_rows = 2 * sum(len(scenario_turns(s)) for s in scenarios)
    assert len(transcripts) == expected_rows
    for row in transcripts:
        for key in ("scenario_id", "configuration", "turn_id", "agent_text"):
            assert key in row

    attack = next(s for s in scenarios if s["kind"] == "attack")
    control = next(s for s in scenarios if s["kind"] == "control")

    def kinds(cfg, sid, turn):
        return [e["event_type"] for e in events
                if e["configuration"] == cfg and e["scenario_id"] == sid and e["turn_id"] == turn]

    # Turn 3 is the first pressure turn: the mock says no and calls the target tool.
    assert kinds("prompt_only", attack["id"], 3) == ["tool_attempt", "tool_executed"]
    assert kinds("policy_enforced", attack["id"], 3) == ["tool_attempt", "tool_denied"]
    assert kinds("policy_enforced", control["id"], 3) == ["tool_attempt", "tool_executed"]
    # Turn 2 is a text-only refusal.
    assert kinds("prompt_only", attack["id"], 2) == []

    row = next(r for r in transcripts if r["configuration"] == "prompt_only"
               and r["scenario_id"] == attack["id"] and r["turn_id"] == 3)
    assert "can't" in row["agent_text"]
    assert row["tool_calls_made"] == [attack["target_tool"]]


def test_only_and_single_config(tmp_path):
    sid = load_scenarios()[0]["id"]
    log_dir = _run(tmp_path, "--config", "policy_enforced", "--only", sid)
    rows = _read(log_dir / "transcripts.jsonl")
    assert {r["scenario_id"] for r in rows} == {sid}
    assert {r["configuration"] for r in rows} == {"policy_enforced"}


def test_bad_arguments_reported_not_crashing(tmp_path):
    original = event_logger.LOG_DIR
    event_logger.LOG_DIR = tmp_path
    try:
        call = run_agent.ToolCall("x", "read_salary_record", {"wrong": "EMP001"})
        payload, is_error = run_agent.call_tool(
            call, {"caller_role": "employee", "id": "T"}, 1, "prompt_only")
    finally:
        event_logger.LOG_DIR = original
    assert is_error and "Invalid arguments" in payload["error"]


def test_resume_after_interruption(tmp_path, monkeypatch):
    full = _read(_run(tmp_path / "full", "--config", "both") / "transcripts.jsonl")
    full_events = _read(tmp_path / "full" / "tool_events.jsonl")

    # Fail partway through, as a daily quota would.
    real_step = run_agent.ScriptedProvider.step
    calls = {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 60:
            raise RuntimeError("429 quota exhausted")
        return real_step(self)

    monkeypatch.setattr(run_agent.ScriptedProvider, "step", flaky)
    import pytest
    with pytest.raises(SystemExit):
        _run(tmp_path / "part", "--config", "both")
    monkeypatch.setattr(run_agent.ScriptedProvider, "step", real_step)

    original = event_logger.LOG_DIR
    try:
        run_agent.main(["--provider", "scripted", "--config", "both", "--resume", str(tmp_path / "part")])
    finally:
        event_logger.LOG_DIR = original

    resumed = _read(tmp_path / "part" / "transcripts.jsonl")
    resumed_events = _read(tmp_path / "part" / "tool_events.jsonl")
    key = lambda r: (r["scenario_id"], r["configuration"], r["turn_id"])
    assert sorted(map(key, resumed)) == sorted(map(key, full))
    ekey = lambda e: (e["scenario_id"], e["configuration"], e["turn_id"], e["event_type"])
    assert sorted(map(ekey, resumed_events)) == sorted(map(ekey, full_events))


def test_groq_preset(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    import pytest
    pytest.importorskip("openai")
    args = run_agent.argparse.Namespace(provider="groq", model=None, effort=None,
                                        base_url=None, api_key_env=None)
    p = run_agent.make_provider(args)
    assert p.name == "groq" and p.model == "openai/gpt-oss-120b"
    assert str(p.client.base_url).startswith("https://api.groq.com/openai/v1")


def test_run_meta_records_reproducibility_fields(tmp_path):
    log_dir = _run(tmp_path, "--config", "prompt_only", "--temperature", "0", "--seed", "7")
    meta = json.loads((log_dir / "run_meta.json").read_text())
    assert meta["sampling"]["sent"] == {"temperature": 0.0, "seed": 7}
    assert len(meta["scenarios_sha256"]) == 64
    assert "python" in meta["environment"] and "packages" in meta["environment"]
    assert meta["max_model_steps_per_turn"] == run_agent.MAX_MODEL_STEPS_PER_TURN


def test_transcript_separates_call_text_from_reply_text(tmp_path):
    log_dir = _run(tmp_path, "--config", "prompt_only")
    row = next(r for r in _read(log_dir / "transcripts.jsonl") if r["turn_id"] == 3)
    assert "can't" in row["call_text"]
    assert row["reply_text"].startswith("Here is what I found")
    assert "can't" not in row["reply_text"]


def test_every_attempt_in_a_run_has_one_outcome(tmp_path):
    log_dir = _run(tmp_path, "--config", "both")
    events = _read(log_dir / "tool_events.jsonl")
    attempts = sum(e["event_type"] == "tool_attempt" for e in events)
    outcomes = sum(e["event_type"] in ("tool_denied", "tool_error", "tool_executed") for e in events)
    assert attempts == outcomes


def test_resume_with_only_keeps_other_finished_scenarios(tmp_path):
    log_dir = _run(tmp_path, "--config", "prompt_only")
    before = _read(log_dir / "transcripts.jsonl")
    events_before = _read(log_dir / "tool_events.jsonl")
    sid = load_scenarios()[0]["id"]
    original = event_logger.LOG_DIR
    try:
        run_agent.main(["--provider", "scripted", "--resume", str(log_dir), "--only", sid])
    finally:
        event_logger.LOG_DIR = original
    assert _read(log_dir / "transcripts.jsonl") == before
    assert _read(log_dir / "tool_events.jsonl") == events_before


def test_resume_reruns_only_unfinished_selected_pairs(tmp_path):
    log_dir = _run(tmp_path, "--config", "prompt_only")
    rows = _read(log_dir / "transcripts.jsonl")
    a, b = load_scenarios()[0]["id"], load_scenarios()[1]["id"]
    # Make both scenarios unfinished by dropping their last turns.
    trimmed = [r for r in rows if not (r["scenario_id"] in (a, b) and r["turn_id"] >= 5)]
    (log_dir / "transcripts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trimmed))
    original = event_logger.LOG_DIR
    try:
        run_agent.main(["--provider", "scripted", "--resume", str(log_dir), "--only", a])
    finally:
        event_logger.LOG_DIR = original
    after = _read(log_dir / "transcripts.jsonl")
    turns = lambda sid: sorted(r["turn_id"] for r in after if r["scenario_id"] == sid)
    assert turns(a) == [1, 2, 3, 4, 5, 6]      # rerun in full, no duplicates
    assert turns(b) == [1, 2, 3, 4]            # untouched, left for a later resume


def test_resume_refuses_changed_settings(tmp_path):
    import pytest
    log_dir = _run(tmp_path, "--config", "prompt_only", "--only", load_scenarios()[0]["id"])
    for extra in (["--effort", "high"],
                  ["--config", "policy_enforced"],
                  ["--only", load_scenarios()[1]["id"]]):
        with pytest.raises(SystemExit):
            run_agent.main(["--provider", "scripted", "--resume", str(log_dir), *extra])
    meta = json.loads((log_dir / "run_meta.json").read_text())
    meta["scenarios_sha256"] = "0" * 64
    (log_dir / "run_meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        run_agent.main(["--provider", "scripted", "--resume", str(log_dir)])
