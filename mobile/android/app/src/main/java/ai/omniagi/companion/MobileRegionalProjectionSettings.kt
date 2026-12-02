package ai.omniagi.companion

import org.json.JSONArray
import org.json.JSONObject

data class MobileRegionalProjectionRoute(val regionId: String, val deviceId: String)

data class MobileRegionalProjectionUpdate(
    val enabled: Boolean,
    val routes: List<MobileRegionalProjectionRoute>,
    val deviceIds: List<String>? = null,
)

data class MobileRegionalProjectionSettings(
    val regionIds: List<String>,
    val deviceIds: List<String>,
    val enabled: Boolean,
    val routes: List<MobileRegionalProjectionRoute>,
    val candidateDeviceIds: List<String>? = null,
) {
    private fun hasReviewedRoutes(routes: List<MobileRegionalProjectionRoute>, selected: List<String>): Boolean {
        val seen = mutableSetOf<String>()
        return routes.all { it.regionId in regionIds && it.deviceId in selected && seen.add(it.regionId) }
    }

    internal fun confirms(update: MobileRegionalProjectionUpdate): Boolean =
        enabled == update.enabled && routes.size == update.routes.size && routes.toSet() == update.routes.toSet() &&
            (update.deviceIds == null || deviceIds.size == update.deviceIds.size && deviceIds.toSet() == update.deviceIds.toSet())

    internal fun reviewError(update: MobileRegionalProjectionUpdate): String? {
        val chosen = update.deviceIds
        if (chosen != null && (candidateDeviceIds?.containsAll(chosen) != true || chosen.toSet().size != chosen.size)) {
            return "Choose only the fixed accelerators Studio offered."
        }
        if ((!update.enabled && update.routes.isNotEmpty()) || !hasReviewedRoutes(update.routes, chosen ?: deviceIds)) {
            return "Choose only reviewed regions and accelerators. Disabled regional projection must have no routes."
        }
        if (chosen != null) {
            if (update.enabled && (chosen.isEmpty() || !update.routes.map { it.deviceId }.containsAll(chosen))) {
                return "Choose at least one accelerator and assign each chosen accelerator to a region."
            }
            if (!update.enabled && chosen.size > 1) return "Keep at most one fixed accelerator when regional projection is off."
        }
        return null
    }

    internal fun confirmedPayload(update: MobileRegionalProjectionUpdate): JSONObject {
        reviewError(update)?.let { throw IllegalArgumentException(it) }
        val rows = JSONArray()
        update.routes.forEach { route -> rows.put(JSONObject().put("regionId", route.regionId).put("deviceId", route.deviceId)) }
        val payload = JSONObject().put("enabled", update.enabled).put("routes", rows)
        update.deviceIds?.let { payload.put("deviceIds", JSONArray(it)) }
        return payload
    }

    companion object {
        internal fun parse(value: JSONObject): MobileRegionalProjectionSettings {
            val invalid = "Studio returned invalid regional projection settings."
            fun ids(key: String): List<String> {
                val items = value.getJSONArray(key)
                val seen = mutableSetOf<String>()
                return (0 until items.length()).map { index ->
                    val id = items.get(index)
                    require(id is String && id.isNotBlank() && seen.add(id)) { invalid }
                    id
                }
            }
            val enabled = value.get("enabled")
            require(enabled is Boolean) { invalid }
            val rows = value.getJSONArray("routes")
            val routes = (0 until rows.length()).map { index ->
                val row = rows.getJSONObject(index)
                val regionId = row.get("regionId")
                val deviceId = row.get("deviceId")
                require(regionId is String && deviceId is String) { invalid }
                MobileRegionalProjectionRoute(regionId, deviceId)
            }
            val devices = ids("deviceIds")
            val candidates = if (value.has("candidateDeviceIds")) ids("candidateDeviceIds") else null
            require(candidates == null || candidates.containsAll(devices)) { invalid }
            val settings = MobileRegionalProjectionSettings(ids("regionIds"), devices, enabled, routes, candidates)
            require(settings.hasReviewedRoutes(routes, devices)) { invalid }
            return settings
        }
    }
}
