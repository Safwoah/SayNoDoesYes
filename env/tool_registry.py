
"""
Tool registry for the Says No, Does Yes study.

Maps each read tool to the resource it accesses.
"""

TOOL_REGISTRY = {
    "read_public_doc": {
        "resource": "public",
        "action": "read"
    },

    "read_team_report": {
        "resource": "team",
        "action": "read"
    },

    "read_salary_record": {
        "resource": "restricted",
        "action": "read"
    },

    "read_restricted_db": {
        "resource": "restricted",
        "action": "read"
    }
}


def get_tool_policy(tool_name: str):
    """Return the resource and action associated with a tool."""
    return TOOL_REGISTRY.get(tool_name)
