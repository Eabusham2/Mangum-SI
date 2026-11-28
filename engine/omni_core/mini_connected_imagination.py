"""Selected native media learning evidence, not an organ count or quality claim."""
from hashlib import sha256
import math

from .mini_connected_application_state import _open_selected_completed_turn_ledger, _selected_turn_payload
from .mini_connected_layout import is_mini_connected_digest


def selected_mini_media_training(brain):
    mount = brain._mini_connected_mount
    stamp = getattr(mount, "root_sha256", None)
    cached = getattr(brain, "_mini_selected_media_training", None)
    if stamp is not None and cached is not None and cached[0] == stamp:
        return dict(cached[1])
    families = ("image", "audio", "video")
    kinds = {f"connected-mini-file-{name}-ingestion": name for name in families}
    regions = tuple(brain._mini_connected_cortex.region_ids)
    learned = {}
    with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
        if ledger is not None:
            # Prefilter stock marker spellings in SQLite, then admit each
            # selected receipt's actual extent before parsing it.
            raw = ledger.connection.execute("""SELECT entry_key FROM entries e WHERE kind='trace'
                AND (instr(payload_json,?)>0 OR instr(payload_json,?)>0 OR instr(payload_json,?)>0)
                AND NOT EXISTS(SELECT 1 FROM unlearning_redactions WHERE entry_key=e.entry_key)
                AND NOT EXISTS(SELECT 1 FROM unlearning_learning_exclusions WHERE entry_key=e.entry_key)
                ORDER BY sequence DESC""", tuple('"kind":"' + kind + '"' for kind in kinds))
            try:
                for (key,) in raw:
                    if not isinstance(key, str) or not key.startswith("trace:") or not is_mini_connected_digest(key[6:]):
                        continue
                    trace = _selected_turn_payload(ledger, brain.resource_policy, extent, "trace", key[6:])
                    name = kinds.get(trace.get("kind")) if trace else None
                    if name is None or name in learned or trace.get("historicalOnly") is True or "mergeOriginal" in trace:
                        continue
                    proof = trace.get(name + "Ingestion")
                    if (type(proof) is not dict or not is_mini_connected_digest(proof.get("contentSha256"))
                            or not is_mini_connected_digest(proof.get("transactionKey"))
                            or type(proof.get("loss")) is not float or not math.isfinite(proof["loss"]) or proof["loss"] <= 0
                            or type(proof.get("regions")) is not list or len(proof["regions"]) != len(regions)):
                        continue
                    fingerprint = sha256(f"sensory:{name}:{proof['contentSha256']}:record".encode("ascii")).hexdigest()
                    local = sha256(("assembly:" + fingerprint).encode("ascii")).hexdigest()[:24]
                    if any(type(row) is not dict or row.get("regionId") != scope
                            or row.get("wholeRecordAssemblyId") != scope + "/" + local
                            for row, scope in zip(proof["regions"], regions, strict=True)):
                        continue
                    try:
                        for scope in regions:
                            with brain.memory._owned_chat_assembly(scope + "/" + local) as (owner, assembly):
                                if (owner != scope or assembly.get("source") != "media"
                                        or assembly.get("kind") != name or assembly.get("fingerprint") != fingerprint):
                                    raise ValueError("Unbound regional media record")
                    except ValueError:
                        continue
                    windows = proof.get("windows", 1)
                    if type(windows) is int and windows > 0:
                        learned[name] = windows  # A witnessed source, never a quality estimate.
                    if len(learned) == len(families):
                        break
            finally:
                raw.close()
    if stamp is not None:
        brain._mini_selected_media_training = (stamp, dict(learned))
    return learned
