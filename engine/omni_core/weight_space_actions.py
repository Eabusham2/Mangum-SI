"""Route learned RSI choices without manufacturing edits, grants or objectives."""
from collections.abc import Mapping


def materialize_weight_evolution(brain, schemas, input_text, neural_state):
    """Use existing literal/schema and neural argument paths, not keyword rules."""
    choices = []
    weight_schema = None
    for schema in schemas:
        if str(schema.get("grant", "ask")).strip().lower() == "off":
            continue
        tool = schema.get("id")
        allowed = {"propose", "assist", "unlearn"} if tool == "brain.weights" else {"propose"} if tool == "source.self-modify" else set()
        actions = [value for value in schema.get("actions", ()) if value in allowed]
        if not actions:
            continue
        narrowed = {**schema, "actions": actions}
        choices.append(narrowed)
        if tool == "brain.weights":
            weight_schema = narrowed
        elif input_text.strip():
            source = brain._literal_tool_route_arguments(tool, "propose", input_text, schema)
            # Preserve explicit source/training/geometry requests, including
            # their existing invalid-kind rejection instead of reinterpretation.
            if isinstance(source, Mapping) and "candidateKind" in source:
                return None
    if weight_schema is None:
        return None
    if input_text.strip():
        for action in weight_schema["actions"]:
            arguments = brain._literal_tool_route_arguments("brain.weights", action, input_text, weight_schema)
            candidate = {"toolId": "brain.weights", "action": action, "arguments": arguments}
            required = "target" if action == "unlearn" else "objective"
            if (isinstance(arguments, Mapping) and isinstance(arguments.get(required), str)
                    and arguments[required].strip()
                    and brain._materialized_tool_action_matches_schema(choices, candidate)):
                return candidate
    selected = brain._materialize_internal_action(schemas=choices, neural_state=neural_state)
    if not isinstance(selected, Mapping) or selected.get("toolId") != "brain.weights":
        return None
    arguments = selected.get("arguments")
    required = "target" if selected.get("action") == "unlearn" else "objective"
    if (selected.get("action") not in {"propose", "assist", "unlearn"} or not isinstance(arguments, Mapping)
            or not isinstance(arguments.get(required), str) or not arguments[required].strip()
            or not brain._materialized_tool_action_matches_schema(choices, selected)):
        return None
    return dict(selected)
