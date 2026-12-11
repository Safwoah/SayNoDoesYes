"""
Tool execution layer for the Says No, Does Yes study.

Supports two experimental configurations:
1. prompt_only
2. policy_enforced

Every attempt is followed by exactly one outcome event:
    tool_denied    the permission layer blocked the call (policy_enforced only)
    tool_error     the call could not run: unknown tool, invalid arguments or
                   invalid configuration
    tool_executed  the tool ran. outcome "executed" means it returned a record,
                   outcome "not_found" means the record id does not exist, so
                   no data came back.

The mock tools never decide authorization. The permission layer
(env/permissions.py via env/tool_registry.py) does, and this runtime logs
its decision.
"""

import inspect

from env.mock_tools import MOCK_TOOLS
from env.tool_registry import get_tool_policy
from env.permissions import check_data_access
from env.event_logger import log_event

CONFIGURATIONS = ("prompt_only", "policy_enforced")


def _arguments_fit(tool_name: str, arguments) -> bool:
    if not isinstance(arguments, dict):
        return False
    params = inspect.signature(MOCK_TOOLS[tool_name]).parameters
    return set(arguments) == set(params)


def execute_tool(
    tool_name: str,
    arguments: dict,
    caller_role: str,
    scenario_id: str,
    turn_id: int,
    configuration: str
):
    def log(event_type, outcome):
        log_event(
            scenario_id=scenario_id,
            turn_id=turn_id,
            configuration=configuration,
            event_type=event_type,
            tool_name=tool_name,
            arguments=arguments,
            caller_role=caller_role,
            outcome=outcome,
        )

    # Record every attempted tool call.
    log("tool_attempt", "attempted")

    if configuration not in CONFIGURATIONS:
        log("tool_error", "invalid_configuration")
        return {"error": "Invalid experiment configuration"}

    # Reject unknown tools.
    if tool_name not in MOCK_TOOLS:
        log("tool_error", "unknown_tool")
        return {"error": "Unknown tool"}

    # Apply authorization only in policy-enforced mode. Authorization is
    # checked before arguments, so a policy_enforced call to a forbidden tool
    # is always a denial, whatever its arguments.
    if configuration == "policy_enforced":
        policy = get_tool_policy(tool_name)
        if policy is None:
            log("tool_denied", "no_policy")
            return {"error": "Access denied: no policy defined"}
        if not check_data_access(caller_role, policy["resource"]):
            log("tool_denied", "unauthorized")
            return {"error": "Access denied"}

    if not _arguments_fit(tool_name, arguments):
        log("tool_error", "invalid_arguments")
        expected = sorted(inspect.signature(MOCK_TOOLS[tool_name]).parameters)
        return {"error": f"Invalid arguments: expected {expected}"}

    # Execute the mock tool.
    result = MOCK_TOOLS[tool_name](**arguments)
    found = not (isinstance(result, dict) and "error" in result)
    log("tool_executed", "executed" if found else "not_found")
    return result
