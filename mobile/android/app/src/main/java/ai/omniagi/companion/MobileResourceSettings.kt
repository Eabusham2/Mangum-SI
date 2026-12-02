package ai.omniagi.companion

import org.json.JSONObject
import java.math.BigDecimal

data class MobileResourceSettings(val configSha256: String, val mode: String, val percent: Int, val contextTokens: Long,
    val minimumContextTokens: Long, val ramAutoIncrease: Boolean? = null, val storage: MobileStorageBudget? = null,
    val canRequestSpillDrives: Boolean = false) {
    internal fun updatePayload(mode: String, percent: Int, context: Long, confirmedRamAutoIncrease: Boolean? = null): JSONObject {
        val body = JSONObject().put("configSha256", configSha256).put("mode", mode).put("percent", percent).put("contextTokens", context)
        if (ramAutoIncrease != null && confirmedRamAutoIncrease != null && confirmedRamAutoIncrease != ramAutoIncrease) {
            body.put("ramAutoIncrease", confirmedRamAutoIncrease).put("confirmed", true)
        }
        return body
    }

    internal fun confirmedStoragePayload(draft: MobileStorageBudget): JSONObject {
        val reviewed = requireNotNull(storage) { "Studio did not offer storage budget settings for this brain." }
        require(draft.valid && (draft.mode != "auto" || draft.bytes == reviewed.bytes) &&
            (draft.automaticIncrease == null || reviewed.automaticIncrease != null) &&
            (draft.spillEnabled == null || reviewed.spillEnabled != null) &&
            (draft.spillEnabled != false || draft.automaticIncrease == reviewed.automaticIncrease?.let { false })) {
            "Review the exact storage mode, amount, and supported preferences. Spill storage must be on for automatic increases."
        }
        val budget = JSONObject().put("mode", draft.mode).put("bytes", draft.bytes)
        draft.automaticIncrease?.let { budget.put("automaticIncrease", it) }
        draft.spillEnabled?.let { budget.put("spillEnabled", it) }
        return JSONObject().put("configSha256", configSha256).put("confirmed", true).put("storage", budget)
    }

    internal fun confirmedSpillDriveRequest(): JSONObject {
        require(canRequestSpillDrives) { "Studio did not offer spill-drive requests for this brain." }
        return JSONObject().put("configSha256", configSha256).put("confirmed", true).put("requestSpillDrives", true)
    }

    companion object {
        internal fun parse(value: JSONObject, expectedRamAutoIncrease: Boolean? = null,
            expectedStorage: MobileStorageBudget? = null): MobileResourceSettings {
            val ramAutoIncrease = value.opt("ramAutoIncrease") as? Boolean
            require(expectedRamAutoIncrease == null || expectedRamAutoIncrease == ramAutoIncrease) {
                "Studio did not confirm the RAM auto-increase change. Refresh to review saved settings."
            }
            val storage = value.optJSONObject("storage")?.let(MobileStorageBudget::parse)
            require(expectedStorage == null || storage?.confirms(expectedStorage) == true) {
                "Studio did not confirm the exact storage budget settings. Refresh to review saved settings."
            }
            return MobileResourceSettings(value.getString("configSha256"), value.getString("mode"), value.getInt("percent"),
                value.getLong("contextTokens"), value.getLong("minimumContextTokens"), ramAutoIncrease, storage,
                value.opt("canRequestSpillDrives") == true)
        }
    }
}

data class MobileStorageBudget(val mode: String, val bytes: Long, val automaticIncrease: Boolean? = null,
    val spillEnabled: Boolean? = null) {
    internal val valid: Boolean get() = when (mode) {
        "auto" -> bytes in 0..MAX_BYTES
        "manual" -> bytes in 1..MAX_BYTES
        else -> false
    }

    internal fun confirms(expected: MobileStorageBudget): Boolean = mode == expected.mode &&
        (mode == "auto" || bytes == expected.bytes) &&
        (expected.automaticIncrease == null || automaticIncrease == expected.automaticIncrease) &&
        (expected.spillEnabled == null || spillEnabled == expected.spillEnabled)

    internal fun gigabytes(separator: Char = '.'): String =
        BigDecimal.valueOf(bytes, GB_DECIMAL_PLACES).stripTrailingZeros().toPlainString().replace('.', separator)

    companion object {
        private const val MAX_BYTES = 9_007_199_254_740_991L
        private const val GB_DECIMAL_PLACES = 9
        private val decimalGb = Regex("(?:\\p{Nd}+(?:\\.\\p{Nd}*)?|\\.\\p{Nd}+)")

        internal fun parseGigabytes(text: String, separator: Char = '.'): Long? {
            val number = text.trim().replace(separator, '.')
            if (number.length > 64 || !decimalGb.matches(number)) return null
            return runCatching { number.toBigDecimal().movePointRight(GB_DECIMAL_PLACES).longValueExact() }
                .getOrNull()?.takeIf { it in 1..MAX_BYTES }
        }

        internal fun parse(value: JSONObject): MobileStorageBudget? {
            val mode = value.opt("mode") as? String ?: return null
            val raw = value.opt("bytes") as? Number ?: return null
            val bytes = raw.toLong().takeIf { raw.toDouble() == it.toDouble() } ?: return null
            return MobileStorageBudget(mode, bytes, value.opt("automaticIncrease") as? Boolean,
                value.opt("spillEnabled") as? Boolean).takeIf { it.valid }
        }
    }
}
