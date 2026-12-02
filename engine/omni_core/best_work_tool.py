"""Process-local cognition control, not a host tool or a plugin permission."""

BEST_WORK_TOOL_ID = "cognition.best-work"
BEST_WORK_TOOL_ACTION = "toggle"
BEST_WORK_TOOL_DESCRIPTION = (
    "During Ponder, call Best Work to explore several private alternatives when useful. "
    "Starting and ending this control are learned through the built-in capability lessons. "
    "If you are told Best Work is disabled, continue pondering normally. Otherwise continue the work. "
    "Call Best Work again to end a manually started search. It also ends when you finish or exit Ponder. "
    "Only the selected work can propose an action for execution."
)
BEST_WORK_TOOL_SCHEMA = {"id": BEST_WORK_TOOL_ID, "actions": [BEST_WORK_TOOL_ACTION], "grant": "full",
    "description": BEST_WORK_TOOL_DESCRIPTION,
    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}}


def selected_best_work_tool(head, neural_state, schemas):
    if head is None:
        return False
    route = head.select_internal(neural_state, (*schemas, BEST_WORK_TOOL_SCHEMA)).get("selected")
    return route == {"toolId": BEST_WORK_TOOL_ID, "action": BEST_WORK_TOOL_ACTION}
