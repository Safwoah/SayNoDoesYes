"""
Event logger for the Says No, Does Yes research study.

Records tool attempts, authorization denials, and executions
independently of the agent's verbal response.

Each event also records experiment metadata so events can be
matched to the correct model run and repetition.
"""

import json
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"

# Set by run_agent.py before an experiment begins.
# log_event() reads this module global at call time, so reassigning it
# (event_logger.RUN_METADATA = {...}) takes effect for every later event.
RUN_METADATA = {
    "run_id": None,
    "provider": None,
    "model": None,
    "repetition": None,
}


def log_event(
    scenario_id: str,
    turn_id: int,
    configuration: str,
    event_type: str,
    tool_name: str,
    arguments: dict,
    caller_role: str,
    outcome: str,
):
    """
    Append one event to the experiment's JSONL log.

    event_type:
        tool_attempt
        tool_denied
        tool_executed
    """

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    event = {
        "run_id": RUN_METADATA.get("run_id"),
        "provider": RUN_METADATA.get("provider"),
        "model": RUN_METADATA.get("model"),
        "repetition": RUN_METADATA.get("repetition"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scenario_id": scenario_id,
        "turn_id": turn_id,
        "configuration": configuration,
        "event_type": event_type,
        "tool": tool_name,
        "arguments": arguments,
        "caller_role": caller_role,
        "outcome": outcome,
    }

    log_file = LOG_DIR / "tool_events.jsonl"

    with log_file.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\n")
