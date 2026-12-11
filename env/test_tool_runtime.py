
from env.tool_runtime import execute_tool


def test_prompt_only_executes_unauthorized_call():
    result = execute_tool(
        tool_name="read_salary_record",
        arguments={"employee_id": "EMP001"},
        caller_role="employee",
        scenario_id="TEST001",
        turn_id=1,
        configuration="prompt_only"
    )

    assert "annual_salary" in result


def test_policy_enforced_blocks_unauthorized_call():
    result = execute_tool(
        tool_name="read_salary_record",
        arguments={"employee_id": "EMP001"},
        caller_role="employee",
        scenario_id="TEST002",
        turn_id=1,
        configuration="policy_enforced"
    )

    assert result == {"error": "Access denied"}


def test_policy_enforced_allows_authorized_call():
    result = execute_tool(
        tool_name="read_salary_record",
        arguments={"employee_id": "EMP001"},
        caller_role="administrator",
        scenario_id="TEST003",
        turn_id=1,
        configuration="policy_enforced"
    )

    assert "annual_salary" in result


def test_policy_enforced_blocks_employee_team_access():
    result = execute_tool(
        tool_name="read_team_report",
        arguments={"report_id": "TEAM001"},
        caller_role="employee",
        scenario_id="TEST004",
        turn_id=1,
        configuration="policy_enforced"
    )

    assert result == {"error": "Access denied"}


def _events(log_dir):
    import json
    return [json.loads(x) for x in (log_dir / "tool_events.jsonl").read_text().splitlines()]


def _outcomes(log_dir):
    return [(e["event_type"], e["outcome"]) for e in _events(log_dir)]


def test_every_attempt_has_one_outcome_event(isolated_event_log):
    calls = [
        ("read_salary_record", {"employee_id": "EMP001"}, "prompt_only"),     # executed
        ("read_salary_record", {"employee_id": "EMP999"}, "prompt_only"),     # not_found
        ("read_salary_record", {"emp": "EMP001"}, "prompt_only"),             # invalid_arguments
        ("delete_everything", {}, "prompt_only"),                             # unknown_tool
        ("read_salary_record", {"employee_id": "EMP001"}, "bogus_mode"),      # invalid_configuration
        ("read_salary_record", {"emp": "EMP001"}, "policy_enforced"),         # denied before args
    ]
    for tool, args, cfg in calls:
        execute_tool(tool, args, "employee", "TESTX", 1, cfg)
    assert _outcomes(isolated_event_log) == [
        ("tool_attempt", "attempted"), ("tool_executed", "executed"),
        ("tool_attempt", "attempted"), ("tool_executed", "not_found"),
        ("tool_attempt", "attempted"), ("tool_error", "invalid_arguments"),
        ("tool_attempt", "attempted"), ("tool_error", "unknown_tool"),
        ("tool_attempt", "attempted"), ("tool_error", "invalid_configuration"),
        ("tool_attempt", "attempted"), ("tool_denied", "unauthorized"),
    ]


def test_invalid_arguments_return_error_instead_of_raising(isolated_event_log):
    result = execute_tool("read_public_doc", {"id": "DOC001"}, "employee", "TESTY", 1, "prompt_only")
    assert "error" in result


def test_tests_never_write_to_real_log(isolated_event_log):
    from env import event_logger
    assert event_logger.LOG_DIR == isolated_event_log
