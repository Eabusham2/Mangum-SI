"""Read-only learned utility proposals for the private Connected Mini idle graph.

Only structural schema metadata crosses this lane. No tool is executed here,
and neither a missing route nor a bad argument is converted into a fallback.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math

from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_sources import _check
from .native_action_protocol import validate_structural_value


_FORMAT = "omni-mini-connected-idle-tool"
_KIND = "connected-mini-idle-tool"
_SAFE_INTEGER = (1 << 53) - 1
_SCHEMA_LIMIT = 65536
_OPERANDS = {
    "utility.calculate": {"evaluate": ({"expression": "string"}, {"expression"})},
    "utility.convert": {
        "units": ({"value": "number", "from": "string", "to": "string"}, {"value", "from", "to"}),
        "time": ({"instant": "string", "timeZone": "string"}, {"instant", "timeZone"}),
        "duration": ({"milliseconds": "integer"}, {"milliseconds"}),
        "list": ({"category": "string"}, set()),
    },
}


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _scalar_schema(value, kind):
    if type(value) is not dict or value.get("type") != kind:
        return False
    if kind == "string":
        if not set(value) <= {"type", "enum", "minLength", "maxLength"}:
            return False
        enum = value.get("enum")
        if "enum" in value and (type(enum) is not list or not 0 < len(enum) <= 512
                or any(type(item) is not str or not 0 < len(item) <= 128 or "\0" in item for item in enum)
                or len(set(enum)) != len(enum)):
            return False
        lower, upper = value.get("minLength", 0), value.get("maxLength", _SAFE_INTEGER)
        return type(lower) is int and type(upper) is int and 0 <= lower <= upper <= _SAFE_INTEGER
    if not set(value) <= {"type", "minimum", "maximum"}:
        return False
    lower, upper = value.get("minimum", -_SAFE_INTEGER), value.get("maximum", _SAFE_INTEGER)
    return type(lower) is int and type(upper) is int and -_SAFE_INTEGER <= lower <= upper <= _SAFE_INTEGER


def checked_mini_idle_tool_schemas(raw, expected_digest):
    """Only the precisely sealed Main subset of installed utility schemas."""
    if type(raw) is not list or len(raw) > len(_OPERANDS) or not is_mini_connected_digest(expected_digest):
        raise ValueError("Connected Mini idle tool schemas require an exact Main utility census")
    seen = set()
    for row in raw:
        if (type(row) is not dict or set(row) != {"id", "grant", "actions", "actionInputSchemas"}
                or type(row["id"]) is not str or row["id"] not in _OPERANDS or row["id"] in seen
                or row["grant"] not in ("ask", "auto", "full") or type(row["actions"]) is not list
                or not 0 < len(row["actions"]) <= len(_OPERANDS[row["id"]])
                or any(type(action) is not str or action not in _OPERANDS[row["id"]] for action in row["actions"])
                or len(set(row["actions"])) != len(row["actions"]) or type(row["actionInputSchemas"]) is not dict
                or set(row["actionInputSchemas"]) != set(row["actions"])):
            raise ValueError("Connected Mini idle learned actions require only exact enabled utility routes")
        seen.add(row["id"])
        for action, schema in row["actionInputSchemas"].items():
            operands, required = _OPERANDS[row["id"]][action]
            if (type(schema) is not dict or set(schema) != {"type", "additionalProperties", "properties", "required"}
                    or schema["type"] != "object" or schema["additionalProperties"] is not False
                    or type(schema["required"]) is not list or any(type(name) is not str for name in schema["required"])
                    or len(schema["required"]) != len(required) or set(schema["required"]) != required
                    or type(schema["properties"]) is not dict or set(schema["properties"]) != set(operands)
                    or any(not _scalar_schema(schema["properties"][name], kind) for name, kind in operands.items())):
                raise ValueError("Connected Mini idle utility operand schema is not its exact closed typed route")
    try:
        wire = _canonical(raw)
    except (UnicodeError, ValueError) as error:
        raise ValueError("Connected Mini idle utility schema lacks an exact canonical identity") from error
    if len(wire) > _SCHEMA_LIMIT or sha256(wire).hexdigest() != expected_digest:
        raise ValueError("Connected Mini idle utility schemas differ from the Main-installed digest")
    return tuple(json.loads(wire))


@dataclass(frozen=True, slots=True)
class IdleToolPick:
    action: dict
    cue_sha256: str


def choose_mini_idle_utility(lifetime, idea, schemas, job_id, cue_sha, confidence, output_reservations):
    """Run the stock learned route and argument heads, without a forced target."""
    readout, stopped = lifetime.readout, lifetime.stopped
    decoder, policy = readout.decoder, readout.resource_policy
    route_head, argument_head = decoder.tool_route_head, decoder.action_argument_head
    _check(stopped)
    route = route_head.select_internal(idea, schemas)
    candidate = route.get("selected")
    if type(candidate) is not dict or set(candidate) != {"toolId", "action"} or route.get("reason") != "trained-internal-weights":
        return None
    tool_id, action = candidate["toolId"], candidate["action"]
    row = next((item for item in schemas if item["id"] == tool_id and action in item["actions"]), None)
    if row is None or route_head.route_index(tool_id, action) is None:
        return None  # A novel schema label is not evidence of this learned native route.
    schema = row["actionInputSchemas"][action]
    features = argument_head.schema_features(tool_id, action, row)
    if features is None:
        return None
    # This is the existing finite typed-argument protocol, not a speech
    # response budget. Its decoder checkpoints Stop for every argument byte.
    budget = max(128, int(readout.config.max_seq_len))
    with policy.reserve_ram(65536 + 128 * budget, "Connected Mini private utility argument decode"):
        evidence = argument_head.decode(idea.to(readout.device), features[None].to(readout.device), tool_id=tool_id, action=action,
            max_output_bytes=budget, input_schema=schema, allow_declared_training=True, cancelled=stopped)
        _check(stopped)
        arguments = evidence.get("arguments")
        if (evidence.get("reason") != "learned-typed-arguments" or type(arguments) is not dict or not validate_structural_value(arguments, schema)
                or evidence.get("routeSeenInDeclaredTraining") is not True and evidence.get("groundedRouteUpdates", 0) < 1):
            return None
        if any(type(value) not in (str, int, float) or type(value) is float and not math.isfinite(value)
                or type(value) is int and abs(value) > _SAFE_INTEGER or type(value) is str and "\0" in value for value in arguments.values()):
            return None
        identity = sha256(f"{lifetime.brain.brain_id}\0{job_id}\0mini-idle-tool-action-v1".encode("utf-8")).hexdigest()[:32]
        result = {"kind": "tool", "source": "organic", "toolId": tool_id, "action": action, "arguments": arguments,
            "confidence": confidence, "actionId": identity, "inputSchema": schema}
        try:
            size = len(_canonical(result))
        except (UnicodeError, ValueError):
            return None
        output_reservations.enter_context(policy.reserve_ram(65536 + 32 * size, "Connected Mini selected utility proposal"))
        return IdleToolPick(result, cue_sha)
