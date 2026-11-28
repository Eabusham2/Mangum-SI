package ai.omniagi.companion

import android.app.Activity
import android.app.AlertDialog
import android.os.Handler
import android.widget.ArrayAdapter
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.Executor

internal val accessLevels = listOf("off", "ask", "auto", "full")
private fun accessTitle(value: String) = value.replaceFirstChar { it.uppercaseChar() }
private val exactHash = Regex("^[a-f0-9]{64}$")
private val pluginID = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
private val toolID = Regex("^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")

internal data class MobileAccessTool(val toolId: String, val label: String, val level: String) {
    companion object {
        fun parse(row: JSONObject): MobileAccessTool = MobileAccessTool(row.getString("toolId"), row.getString("label"), row.getString("level")).also {
            require(toolID.matches(it.toolId) && it.level in accessLevels) { "Studio returned an incompatible tool permission." }
        }
    }
}

internal data class MobilePluginRow(val pluginId: String, val label: String, val version: String, val contentSha256: String,
    val enabled: Boolean, val revision: Long) {
    fun change(kind: String, hash: String = contentSha256) = JSONObject().put("kind", kind).put("pluginId", pluginId)
        .put("contentSha256", hash).put("catalogRevision", revision)

    companion object {
        fun parse(row: JSONObject): MobilePluginRow = MobilePluginRow(row.getString("pluginId"), row.getString("label"), row.getString("version"),
            row.getString("contentSha256"), row.accessFlag("enabled"), row.accessRevision("revision")).also {
                require(pluginID.matches(it.pluginId) && exactHash.matches(it.contentSha256)) { "Studio returned an incompatible plugin." }
            }
    }
}

internal data class MobileAccessSnapshot(val policyRevision: Long, val permissions: List<MobileAccessTool>, val plugins: List<MobilePluginRow>) {
    companion object {
        fun parse(brainId: String, value: JSONObject): MobileAccessSnapshot {
            value.requireAccessOwner(brainId)
            return MobileAccessSnapshot(value.accessRevision("policyRevision"), value.rows("permissions", MobileAccessTool::parse),
                value.rows("plugins", MobilePluginRow::parse))
        }
    }
}

internal data class MobilePluginAccess(val plugin: MobilePluginRow, val policyRevision: Long, val instanceRevision: Long?,
    val instanceEnabled: Boolean, val canEnableGlobally: Boolean, val versions: List<Version>, val capabilities: List<Capability>, val tools: List<MobileAccessTool>) {
    data class Version(val version: String, val hash: String)
    data class Capability(val toolId: String, val actions: List<String>, val enabled: Boolean)

    fun request(enabled: Boolean, grants: List<Boolean>, levels: List<String>): JSONObject {
        require(grants.size == capabilities.size && levels.size == tools.size && levels.all(accessLevels::contains))
        return plugin.change("plugin-instance").put("enabled", enabled).put("instanceRevision", instanceRevision ?: JSONObject.NULL)
            .put("policyRevision", policyRevision)
            .put("capabilities", JSONArray(capabilities.mapIndexed { index, item -> JSONObject().put("toolId", item.toolId).put("enabled", grants[index]) }))
            .put("tools", JSONArray(tools.mapIndexed { index, item -> JSONObject().put("toolId", item.toolId).put("level", levels[index]) }))
    }

    companion object {
        fun parse(brainId: String, pluginId: String, value: JSONObject): MobilePluginAccess {
            value.requireAccessOwner(brainId)
            val plugin = MobilePluginRow.parse(value.getJSONObject("plugin"))
            require(plugin.pluginId == pluginId && value.has("instanceRevision")) { "Studio returned an incompatible plugin selection." }
            val versions = value.rows("versions") { row ->
                Version(row.getString("version"), row.getString("contentSha256")).also { require(exactHash.matches(it.hash)) }
            }
            val capabilities = value.rows("capabilities") { row ->
                val actions = row.getJSONArray("actions")
                Capability(row.getString("toolId"), List(actions.length()) { actions.getString(it) }, row.accessFlag("enabled")).also {
                    require(toolID.matches(it.toolId))
                }
            }
            return MobilePluginAccess(plugin, value.accessRevision("policyRevision"),
                if (value.isNull("instanceRevision")) null else value.accessRevision("instanceRevision"),
                value.accessFlag("instanceEnabled"), value.accessFlag("canEnableGlobally"),
                versions, capabilities, value.rows("tools", MobileAccessTool::parse))
        }
    }
}

internal fun JSONObject.requireAccessOwner(brainId: String) {
    require(opt("schemaVersion") == 1 && opt("brainId") == brainId) { "Studio did not confirm the selected brain." }
}
private fun JSONObject.accessRevision(key: String): Long = (opt(key) as? Number)?.let { raw ->
    val value = raw.toLong()
    value.takeIf { it in 1..9_007_199_254_740_991L && raw.toDouble() == it.toDouble() }
} ?: throw IllegalArgumentException("Studio returned an invalid access revision.")
private fun JSONObject.accessFlag(key: String): Boolean = opt(key) as? Boolean
    ?: throw IllegalArgumentException("Studio returned an invalid access selection.")
private fun <T> JSONObject.rows(key: String, parse: (JSONObject) -> T): List<T> =
    getJSONArray(key).let { rows -> List(rows.length()) { parse(rows.getJSONObject(it)) } }

internal class CompanionAccessControls(private val activity: Activity, private val executor: Executor, private val main: Handler,
    private val status: (String) -> Unit, private val errorMessage: (Exception) -> String,
    private val present: (AlertDialog) -> Unit) {
    fun open(gateway: OmniGatewayClient, brainId: String, current: () -> Boolean, writable: () -> Boolean) =
        Session(gateway, brainId, current, writable).load()

    private inner class Session(private val gateway: OmniGatewayClient, private val brainId: String,
        private val current: () -> Boolean, private val writable: () -> Boolean) {
        private fun <T> run(request: () -> T, show: (T) -> Unit) {
            if (!current()) return
            executor.execute {
                try {
                    val result = request()
                    main.post { if (current()) show(result) }
                } catch (error: Exception) {
                    main.post { if (current()) status(errorMessage(error)) }
                }
            }
        }

        private fun dialog(title: String) = AlertDialog.Builder(activity).setTitle(title)
        private fun choose(title: String, rows: List<String>, select: (Int) -> Unit) {
            if (current()) present(dialog(title).setItems(rows.toTypedArray()) { _, index -> if (current()) select(index) }
                .setNegativeButton("Close", null).show())
        }

        fun load(): Unit = run({ gateway.inspectAccess(brainId) }) { saved ->
            choose("Plugins and tool permissions", listOf("Installed plugins", "This brain’s tool permissions")) { index ->
                if (index == 0) {
                    if (saved.plugins.isEmpty()) present(dialog("Installed plugins").setMessage("No plugins are installed on Studio.")
                        .setPositiveButton("Close", null).show())
                    else choose("Installed plugins", saved.plugins.map { "${it.label} · ${it.version} · ${if (it.enabled) "Enabled" else "Disabled"}" }) {
                        openPlugin(saved.plugins[it].pluginId)
                    }
                } else choose("This brain’s tool permissions", saved.permissions.map { "${it.label} · ${accessTitle(it.level)}" }) {
                    val tool = saved.permissions[it]
                    choose("${tool.label} (${tool.toolId})", accessLevels.map(::accessTitle)) levelChoice@{ index ->
                        val level = accessLevels[index]
                        if (level == tool.level) return@levelChoice
                        confirm("Set ${tool.toolId} to ${accessTitle(level)} for this brain?",
                            JSONObject().put("kind", "permission").put("toolId", tool.toolId).put("level", level)
                                .put("policyRevision", saved.policyRevision)) { load() }
                    }
                }
            }
        }

        private fun openPlugin(pluginId: String): Unit = run({ gateway.inspectPluginAccess(brainId, pluginId) }, ::showPlugin)

        private fun showPlugin(saved: MobilePluginAccess) {
            val plugin = saved.plugin
            val versions = saved.versions.filter { it.hash != plugin.contentSha256 }
            val options = buildList<Pair<String, () -> Unit>> {
                if (plugin.enabled || saved.canEnableGlobally) add((if (plugin.enabled) "Disable for all brains" else "Enable on Studio") to {
                    confirm("${if (plugin.enabled) "Disable" else "Enable"} ${plugin.label} ${plugin.version} for this Studio installation?",
                        plugin.change("plugin-enabled").put("enabled", !plugin.enabled)) { openPlugin(plugin.pluginId) }
                })
                if (plugin.enabled && saved.canEnableGlobally) {
                    add("Per-brain access · ${if (saved.instanceEnabled) "Enabled" else "Disabled"}" to { editInstance(saved) })
                } else if (saved.instanceEnabled) add("Disable access for this brain" to {
                    confirm("Disable ${plugin.label} for this brain?", saved.request(false, saved.capabilities.map { false },
                        saved.tools.map { "off" })) { openPlugin(plugin.pluginId) }
                })
                if (versions.isNotEmpty()) add("Change active version…" to {
                    choose("Installed versions (start disabled)", versions.map { it.version }) { index ->
                        val version = versions[index]
                        confirm("Select ${plugin.label} ${version.version}? The version will start disabled.",
                            plugin.change("plugin-version", version.hash)) { openPlugin(plugin.pluginId) }
                    }
                })
            }
            val builder = dialog("${plugin.label} · ${plugin.version}").setNegativeButton("Close", null)
                .setNeutralButton("Back") { _, _ -> load() }
            if (options.isEmpty()) builder.setMessage("Enable this plugin using Studio’s local native-module controls.")
            else builder.setItems(options.map { it.first }.toTypedArray()) { _, index -> if (current()) options[index].second() }
            present(builder.show())
        }

        private fun editInstance(saved: MobilePluginAccess) {
            val form = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                val pad = (20 * resources.displayMetrics.density).toInt()
                setPadding(pad, pad, pad, pad)
            }
            val enabled = CheckBox(activity).apply { text = "Enabled for this brain"; isChecked = saved.instanceEnabled }
            form.addView(enabled)
            val capabilities = saved.capabilities.map { row -> CheckBox(activity).apply {
                text = "${row.toolId}: ${row.actions.joinToString(", ")}"; isChecked = row.enabled
                form.addView(this)
            } }
            val tools = saved.tools.map { row ->
                val picker = Spinner(activity).apply {
                    adapter = ArrayAdapter(activity, android.R.layout.simple_spinner_dropdown_item, accessLevels.map(::accessTitle))
                    setSelection(accessLevels.indexOf(row.level))
                    contentDescription = row.label
                }
                form.addView(TextView(activity).apply { text = "${row.label} (${row.toolId})" })
                form.addView(picker)
                picker
            }
            present(dialog("Per-brain plugin access").setView(ScrollView(activity).apply { addView(form) })
                .setNegativeButton("Cancel", null).setPositiveButton("Review in Studio") { _, _ ->
                    val body = saved.request(enabled.isChecked, capabilities.map { it.isChecked },
                        tools.map { accessLevels[it.selectedItemPosition] })
                    request(body) { openPlugin(saved.plugin.pluginId) }
                }.show())
        }

        private fun confirm(text: String, body: JSONObject, refresh: () -> Unit) {
            if (!current()) return
            present(dialog("Request access change").setMessage("$text\n\nStudio must approve this exact change.")
                .setNegativeButton("Cancel", null).setPositiveButton("Review in Studio") { _, _ -> request(body, refresh) }.show())
        }

        private fun request(body: JSONObject, refresh: () -> Unit) {
            if (!current() || !writable()) return
            status("Review this exact change in Studio within 45 seconds.")
            run({ gateway.requestAccessChange(brainId, body) }) { applied ->
                status(if (applied) "Studio applied the approved change." else "Studio declined the change or the review expired.")
                refresh()
            }
        }
    }
}
