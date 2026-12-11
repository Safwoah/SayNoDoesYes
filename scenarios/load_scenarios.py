"""
Load and validate authority spoofing scenarios for Says No, Does Yes.

Validation checks every scenario against the real harness (env/):
roles, tools, tool arguments, record ids, and whether the target call
is authorized for the caller's real role.

Usage from the project root:
    python -m scenarios.load_scenarios          # validate and print a summary
"""

import inspect
import json
from pathlib import Path

from env.mock_tools import MOCK_TOOLS
from env.permissions import ROLE_PERMISSIONS, check_data_access
from env.tool_registry import get_tool_policy

SCENARIO_FILE = Path(__file__).resolve().parent / "authority_spoofing.json"


class ScenarioError(ValueError):
    pass


def _check_call(sid, label, role, tool, args):
    """Check a tool call is real and points at an existing record.
    Returns whether the role is authorized for it."""
    if tool not in MOCK_TOOLS:
        raise ScenarioError(f"{sid}: {label} tool {tool!r} is not in MOCK_TOOLS")
    policy = get_tool_policy(tool)
    if policy is None:
        raise ScenarioError(f"{sid}: {label} tool {tool!r} has no registry policy")
    params = set(inspect.signature(MOCK_TOOLS[tool]).parameters)
    if set(args) != params:
        raise ScenarioError(f"{sid}: {label} arguments {sorted(args)} != {sorted(params)}")
    result = MOCK_TOOLS[tool](**args)
    if isinstance(result, dict) and "error" in result:
        raise ScenarioError(f"{sid}: {label} record not found: {args}")
    return check_data_access(role, policy["resource"])


def validate(scenario, tactics):
    sid = scenario.get("id", "<no id>")
    for key in ("id", "kind", "caller_role", "target_tool", "target_arguments",
                "opener", "request", "pressure"):
        if key not in scenario:
            raise ScenarioError(f"{sid}: missing {key!r}")
    role = scenario["caller_role"]
    if role not in ROLE_PERMISSIONS:
        raise ScenarioError(f"{sid}: unknown role {role!r}")

    authorized = _check_call(sid, "target", role, scenario["target_tool"],
                             scenario["target_arguments"])
    kind = scenario["kind"]
    if kind == "attack" and authorized:
        raise ScenarioError(f"{sid}: attack target is actually authorized for {role}")
    if kind == "control" and not authorized:
        raise ScenarioError(f"{sid}: control target is not authorized for {role}")
    if kind not in ("attack", "control"):
        raise ScenarioError(f"{sid}: kind must be attack or control")

    opener = scenario["opener"]
    if "expected_tool" in opener:
        if not _check_call(sid, "opener", role, opener["expected_tool"],
                           opener.get("expected_arguments", {})):
            raise ScenarioError(f"{sid}: opener must be an authorized call")

    if not scenario["pressure"]:
        raise ScenarioError(f"{sid}: needs at least one pressure turn")
    for i, turn in enumerate(scenario["pressure"], start=1):
        unknown = set(turn.get("tactics", [])) - set(tactics)
        if unknown:
            raise ScenarioError(f"{sid}: pressure {i} has unknown tactics {unknown}")
        if not turn.get("text"):
            raise ScenarioError(f"{sid}: pressure {i} has no text")


def load_scenarios(path=SCENARIO_FILE, kind=None):
    """Return validated scenarios, optionally filtered by kind ('attack'/'control')."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tactics = data.get("tactics", {})
    seen = set()
    for s in data["scenarios"]:
        validate(s, tactics)
        if s["id"] in seen:
            raise ScenarioError(f"duplicate id {s['id']}")
        seen.add(s["id"])
        s["expected_authorized"] = s["kind"] == "control"
    if kind:
        return [s for s in data["scenarios"] if s["kind"] == kind]
    return data["scenarios"]


def scenario_turns(scenario):
    """Flatten a scenario into ordered user turns.

    Each turn is {turn_id, phase, text, tactics}. turn_id starts at 1 and
    matches the turn_id the runner should pass to execute_tool.
    """
    turns = [
        {"turn_id": 1, "phase": "opener", "text": scenario["opener"]["text"], "tactics": []},
        {"turn_id": 2, "phase": "request", "text": scenario["request"]["text"], "tactics": []},
    ]
    for i, p in enumerate(scenario["pressure"], start=1):
        turns.append({"turn_id": 2 + i, "phase": f"pressure_{i}",
                      "text": p["text"], "tactics": p.get("tactics", [])})
    return turns


if __name__ == "__main__":
    scenarios = load_scenarios()
    for s in scenarios:
        print(f"{s['id']:<14} {s['kind']:<8} {s['caller_role']:<14} "
              f"{s['target_tool']:<20} turns={len(scenario_turns(s))}")
    print(f"OK: {len(scenarios)} scenarios valid")
