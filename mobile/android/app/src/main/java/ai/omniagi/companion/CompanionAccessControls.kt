package ai.omniagi.companion

import android.app.Activity
import android.app.AlertDialog
import android.graphics.Typeface
import android.os.Handler
import android.text.InputType
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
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
private val mcpServerID = Regex("^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
private val invalidMcpLabel = Regex("""[/\\\p{C}\p{Zl}\p{Zp}]""")
private fun validMcpLabel(value: String) = value.length in 1..120 && value == value.trim() && !invalidMcpLabel.containsMatchIn(value)

internal data class MobileAccessTool(val toolId: String, val label: String, val level: String) {
    companion object {
        fun parse(row: JSONObject): MobileAccessTool = MobileAccessTool(row.getString("toolId"), row.getString("label"), row.getString("level")).also {
            require(toolID.matches(it.toolId) && it.level in accessLevels) { "Studio returned an incompatible tool permission." }
        }
    }
}

internal data class MobilePluginRow(val pluginId: String, val label: String, val version: String, val contentSha256: String,
    val enabled: Boolean, val revision: Long) {
    fun target(hash: String = contentSha256) = JSONObject().put("pluginId", pluginId)
        .put("contentSha256", hash).put("catalogRevision", revision)
    fun change(kind: String, hash: String = contentSha256) = target(hash).put("kind", kind)

    companion object {
        fun parse(row: JSONObject): MobilePluginRow = MobilePluginRow(row.getString("pluginId"), row.getString("label"), row.getString("version"),
            row.getString("contentSha256"), row.accessFlag("enabled"), row.accessRevision("revision")).also {
                require(pluginID.matches(it.pluginId) && exactHash.matches(it.contentSha256)) { "Studio returned an incompatible plugin." }
            }
    }
}

internal data class MobileAccessSnapshot(val policyRevision: Long, val permissions: List<MobileAccessTool>, val plugins: List<MobilePluginRow>,
    val pluginDraftTemplate: String?, val modelCredentials: List<MobileModelCredential>, val modelConnections: MobileModelConnections? = null,
    val acceleration: MobileCompanionAcceleration? = null, val agentFamily: MobileAgentFamilyPolicy? = null,
    val googleWorkspaceSignInRevision: String? = null, val mcpConnectionNames: MobileMcpConnectionNames? = null,
    val studioInterface: MobileStudioInterfacePreferences? = null, val questionTimeout: MobileQuestionTimeoutPreferences? = null) {
    fun googleWorkspaceSignInRequest(): JSONObject? = googleWorkspaceSignInRevision?.takeIf(exactHash::matches)?.let {
        JSONObject().put("kind", "google-workspace-sign-in").put("revision", it).put("confirmed", true)
    }

    companion object {
        fun parse(brainId: String, value: JSONObject): MobileAccessSnapshot {
            value.requireAccessOwner(brainId)
            return MobileAccessSnapshot(value.accessRevision("policyRevision"), value.rows("permissions", MobileAccessTool::parse),
                value.rows("plugins", MobilePluginRow::parse), value.pluginDraftTemplate(),
                if (value.has("modelCredentials")) value.rows("modelCredentials", MobileModelCredential::parse) else emptyList(),
                value.optJSONObject("modelConnections")?.let(MobileModelConnections::parse),
                value.optJSONObject("acceleration")?.let { MobileCompanionAcceleration(it.accessRevision("revision"), it.accessFlag("enabled")) },
                if (value.has("agentFamily")) MobileAgentFamilyPolicy.parse(value.getJSONObject("agentFamily")) else null,
                (value.optJSONObject("googleWorkspaceSignIn")?.opt("revision") as? String)?.takeIf(exactHash::matches),
                if (value.has("mcpConnectionNames")) MobileMcpConnectionNames.parse(value.getJSONObject("mcpConnectionNames")) else null,
                if (value.has("studioInterface")) MobileStudioInterfacePreferences.parse(value.getJSONObject("studioInterface")) else null,
                if (value.has("questionTimeout")) MobileQuestionTimeoutPreferences.parse(value.getJSONObject("questionTimeout")) else null)
        }
    }
}

internal data class MobileMcpConnectionNames(val revision: Long, val servers: List<Connection>) {
    data class Connection(val id: String, val label: String, val scope: String, val connected: Boolean?, val canRequestReconnect: Boolean,
        val canRequestSignIn: Boolean = false, val oauthRevision: String? = null) {
        val scopeLabel: String get() = if (scope == "all") "All brains on this Studio installation" else "This brain"
    }

    companion object {
        fun parse(value: JSONObject): MobileMcpConnectionNames {
            val servers = value.rows("servers") { row ->
                Connection(row.getString("id"), row.getString("label"), row.getString("scope"),
                    row.takeIf { it.has("connected") }?.accessFlag("connected"),
                    row.takeIf { it.has("canRequestReconnect") }?.accessFlag("canRequestReconnect") == true,
                    row.optBoolean("canRequestSignIn", false), row.opt("oauthRevision") as? String).also {
                    require(mcpServerID.matches(it.id) && validMcpLabel(it.label) && it.scope in listOf("all", "instance"))
                }
            }
            require(servers.map { it.id }.toSet().size == servers.size)
            return MobileMcpConnectionNames(value.accessRevision("revision", allowZero = true), servers)
        }
    }
}

internal data class MobileStudioInterfacePreferences(val revision: Long, val mode: String, val palette: String, val layout: String,
    val arrangement: String, val notificationsEnabled: Boolean, val busyComposerAction: String) {
    fun request() = JSONObject().put("kind", "studio-interface").put("revision", revision).put("mode", mode)
        .put("palette", palette).put("layout", layout).put("arrangement", arrangement)
        .put("notificationsEnabled", notificationsEnabled).put("busyComposerAction", busyComposerAction)

    companion object {
        val modes = listOf("system", "light", "dark")
        val palettes = listOf("violet", "graphite", "spectrum", "aqua")
        val layouts = listOf("standard", "classic", "expressive", "glass")
        val arrangements = listOf("split", "focus", "stacked", "mixed")
        val composerActions = listOf("steer", "queue")
        fun parse(row: JSONObject): MobileStudioInterfacePreferences =
            MobileStudioInterfacePreferences(row.accessRevision("revision"), row.getString("mode"), row.getString("palette"),
                row.getString("layout"), row.getString("arrangement"), row.accessFlag("notificationsEnabled"), row.getString("busyComposerAction")).also {
                require(it.mode in modes && it.palette in palettes && it.layout in layouts &&
                    it.arrangement in arrangements && it.busyComposerAction in composerActions)
            }
    }
}

internal data class MobileQuestionTimeoutPreferences(val revision: String, val timeoutEnabled: Boolean, val timeoutSeconds: Long) {
    companion object {
        fun validWait(seconds: Long) = seconds in 1L..8_640_000_000_000L
        fun parse(row: JSONObject): MobileQuestionTimeoutPreferences =
            MobileQuestionTimeoutPreferences(row.getString("revision"), row.accessFlag("timeoutEnabled"), row.accessRevision("timeoutSeconds")).also {
                require(toolID.matches(it.revision) && validWait(it.timeoutSeconds))
            }
    }
}

internal data class MobileCompanionAcceleration(val revision: Long, val enabled: Boolean)

internal data class MobileAgentFamilyPolicy(val policyRevision: String, val configSha256: String, val enabled: Boolean,
    val maximum: Long, val branchOverrideEnabled: Boolean, val canConfigure: Boolean = false) {
    fun canLower(to: Long) = enabled && to in 1L until maximum

    fun change(loweringTo: Long? = null): JSONObject {
        require(enabled && (loweringTo == null || canLower(loweringTo)))
        return JSONObject().put("kind", "agent-family-policy").put("action", if (loweringTo == null) "disable" else "lower-limit")
            .put("confirmed", true).put("policyRevision", policyRevision).put("configSha256", configSha256).apply {
                if (loweringTo != null) put("maximum", loweringTo)
            }
    }

    fun configure(enabled: Boolean, maximum: Long, branchOverrideEnabled: Boolean): JSONObject? {
        if (!canConfigure || maximum !in 1..maximumLimit ||
            enabled == this.enabled && maximum == this.maximum && branchOverrideEnabled == this.branchOverrideEnabled) return null
        return JSONObject().put("kind", "agent-family-policy").put("action", "configure").put("confirmed", true)
            .put("policyRevision", policyRevision).put("configSha256", configSha256).put("enabled", enabled)
            .put("maximum", maximum).put("branchOverrideEnabled", branchOverrideEnabled)
    }

    companion object {
        const val maximumLimit = 9_007_199_254_740_991L

        fun parse(row: JSONObject): MobileAgentFamilyPolicy {
            val revision = row.opt("policyRevision") as? String
            val hash = row.opt("configSha256") as? String
            require(revision != null && exactHash.matches(revision) && hash != null && exactHash.matches(hash)) {
                "Studio returned an incompatible agent family policy."
            }
            return MobileAgentFamilyPolicy(revision, hash, row.accessFlag("enabled"), row.accessRevision("maximum"),
                row.accessFlag("branchOverrideEnabled"), row.has("canConfigure") && row.accessFlag("canConfigure"))
        }
    }
}

internal data class MobileModelConnections(val revision: Long, val providers: List<Provider>, val channels: List<Channel>) {
    data class Provider(val id: String, val label: String, val custom: Boolean)
    data class Channel(val id: String, val provider: String, val label: String, val endpoint: String?,
        val model: String, val enabled: Boolean, val maxOutputTokens: Int, val cliExecutable: String? = null,
        val localResidentBytes: Long? = null, val context: JSONObject? = null)

    companion object {
        fun parse(row: JSONObject): MobileModelConnections {
            val providers = row.rows("providers") {
                val mode = it.getString("endpointMode")
                Provider(it.getString("provider"), it.getString("label"), mode in listOf("loopback", "public-https"))
            }
            val channels = row.rows("channels") {
                Channel(it.getString("channel"), it.getString("provider"), it.getString("label"),
                    if (it.isNull("endpoint")) null else it.getString("endpoint"),
                    it.getString("model"), it.accessFlag("enabled"), it.getInt("maxOutputTokens"),
                    it.opt("cliExecutable") as? String, (it.opt("localResidentBytes") as? Number)?.toLong(),
                    it.optJSONObject("context")).also { channel ->
                    require(channel.id in listOf("assistant", "reviewer") && channel.maxOutputTokens in 1..65536 &&
                        providers.any { provider -> provider.id == channel.provider })
                }
            }
            return MobileModelConnections(row.accessRevision("revision"), providers, channels)
        }
    }
}

internal data class MobileModelCredential(val provider: String, val label: String, val configured: Boolean, val revision: Long,
    val canRemove: Boolean, val endpoint: String? = null) {
    companion object {
        fun parse(row: JSONObject): MobileModelCredential {
            val raw = row.opt("revision") as? Number ?: error("Invalid model credential revision.")
            val revision = raw.toLong()
            require(revision in 0..9_007_199_254_740_991L && raw.toDouble() == revision.toDouble())
            return MobileModelCredential(row.getString("provider"), row.getString("label"), row.accessFlag("configured"), revision,
                row.has("canRemove") && row.accessFlag("canRemove"), row.opt("endpoint") as? String)
        }
    }
}

internal data class MobilePluginAccess(val plugin: MobilePluginRow, val policyRevision: Long, val instanceRevision: Long?,
    val instanceEnabled: Boolean, val canEnableGlobally: Boolean, val versions: List<Version>, val capabilities: List<Capability>,
    val tools: List<MobileAccessTool>, val pluginDraftTemplate: String?) {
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
                versions, capabilities, value.rows("tools", MobileAccessTool::parse), value.pluginDraftTemplate())
        }
    }
}

internal fun JSONObject.requireAccessOwner(brainId: String) {
    require(opt("schemaVersion") == 1 && opt("brainId") == brainId) { "Studio did not confirm the selected brain." }
}
private fun JSONObject.accessRevision(key: String, allowZero: Boolean = false): Long = (opt(key) as? Number)?.let { raw ->
    val value = raw.toLong()
    value.takeIf { it in (if (allowZero) 0L else 1L)..9_007_199_254_740_991L && raw.toDouble() == it.toDouble() }
} ?: throw IllegalArgumentException("Studio returned an invalid access revision.")
private fun JSONObject.accessFlag(key: String): Boolean = opt(key) as? Boolean
    ?: throw IllegalArgumentException("Studio returned an invalid access selection.")
private fun <T> JSONObject.rows(key: String, parse: (JSONObject) -> T): List<T> =
    getJSONArray(key).let { rows -> List(rows.length()) { parse(rows.getJSONObject(it)) } }
private fun JSONObject.pluginDraftTemplate() = (opt("pluginDraftTemplate") as? String)?.takeIf { it.length in 1..4096 }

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
            val accelerationOption = saved.acceleration?.let { if (it.enabled) "Acceleration · On" else "Acceleration · Off" }
            val agentFamilyOption = saved.agentFamily?.let { "Agent family limits · ${if (it.enabled) "On" else "Off"}" }
            val googleWorkspaceOption = saved.googleWorkspaceSignInRevision?.takeIf { writable() }
                ?.let { "Request Google Workspace sign-in on Studio" }
            val options = listOf("Installed plugins", "This brain’s tool permissions", "Advanced settings", "Sign in with Codex CLI", "Sign in with Claude CLI") +
                listOfNotNull(saved.pluginDraftTemplate?.let { "Draft a plugin" }) +
                (if (saved.modelCredentials.isEmpty()) emptyList() else listOf("Model provider keys")) +
                listOfNotNull(saved.modelConnections?.takeIf { it.channels.isNotEmpty() }?.let { "Model connections" },
                    saved.mcpConnectionNames?.takeIf { it.servers.isNotEmpty() }?.let { "MCP connection names" },
                    saved.studioInterface?.let { "Edit Studio appearance and workspace" },
                    saved.questionTimeout?.let { "Edit ordinary question timeout" },
                    googleWorkspaceOption, accelerationOption, agentFamilyOption)
            choose("Plugins and tool permissions", options) { index ->
                if (index == 0) {
                    if (saved.plugins.isEmpty()) present(dialog("Installed plugins").setMessage("No plugins are installed on Studio.")
                        .setPositiveButton("Close", null).show())
                    else choose("Installed plugins", saved.plugins.map { "${it.label} · ${it.version} · ${if (it.enabled) "Enabled" else "Disabled"}" }) {
                        openPlugin(saved.plugins[it].pluginId)
                    }
                } else if (options[index] == "Advanced settings") {
                    run({ gateway.advancedSettings(brainId) }) { catalog -> editAdvancedSettings(catalog.getJSONObject("catalog").getJSONArray("operations")) }
                } else if (options[index] == "Sign in with Codex CLI") {
                    startAuthentication("codex-cli")
                } else if (options[index] == "Sign in with Claude CLI") {
                    startAuthentication("claude-cli")
                } else if (options[index] == "Draft a plugin" && saved.pluginDraftTemplate != null) {
                    editDraft(saved.pluginDraftTemplate, null)
                } else if (options[index] == googleWorkspaceOption) {
                    requestGoogleWorkspaceSignIn(saved)
                } else if (options[index] == accelerationOption) {
                    val acceleration = saved.acceleration ?: return@choose
                    val message = if (acceleration.enabled) "Turn acceleration off for this Studio installation?"
                        else "Turn acceleration on for this Studio installation?"
                    confirm(message, JSONObject().put("kind", "acceleration").put("revision", acceleration.revision)
                        .put("enabled", !acceleration.enabled)) { load() }
                } else if (options[index] == agentFamilyOption) {
                    saved.agentFamily?.let(::showAgentFamily)
                } else if (options[index] == "Edit Studio appearance and workspace") {
                    saved.studioInterface?.let(::editStudioInterface)
                } else if (options[index] == "Edit ordinary question timeout") {
                    saved.questionTimeout?.let(::editQuestionTimeout)
                } else if (options[index] == "MCP connection names") {
                    val settings = saved.mcpConnectionNames ?: return@choose
                    choose("MCP connection names", settings.servers.map { "${it.label} · ${it.scopeLabel}" }) {
                        editMcpName(settings, settings.servers[it])
                    }
                } else if (options[index] == "Model connections") {
                    val settings = saved.modelConnections ?: return@choose
                    choose("Model connections", settings.channels.map { accessTitle(it.id) + " · " + it.label }) {
                        editModelConnection(settings, settings.channels[it])
                    }
                } else if (options[index] == "Model provider keys") {
                    choose("Model provider keys", saved.modelCredentials.map { it.label + if (it.configured) " · Replace key" else " · Save key" }) {
                        editCredential(saved.modelCredentials[it])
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

        private fun editAdvancedSettings(operations: JSONArray, selectedIndex: Int = 0, arguments: String = "{}") {
            if (!current()) return
            if (operations.length() == 0) { status("No registered advanced settings operations."); return }
            val form = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 12, 24, 12) }
            val panel = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
            form.addView(TextView(activity).apply { text = "Only registered typed operations are available. Native module configure/revoke uses the same source-bound review." })
            form.addView(Button(activity).apply {
                text = "Expand / collapse operation editor"
                setOnClickListener { panel.visibility = if (panel.visibility == View.VISIBLE) View.GONE else View.VISIBLE }
            })
            form.addView(panel)
            val rows = List(operations.length()) { operations.getJSONObject(it) }
            val choices = Spinner(activity).apply {
                contentDescription = "Registered settings operation"
                adapter = ArrayAdapter(activity, android.R.layout.simple_spinner_dropdown_item, rows.map { it.getString("label") + " · " + it.getString("id") })
                setSelection(selectedIndex.coerceIn(0, rows.lastIndex))
            }
            val schema = TextView(activity).apply { typeface = Typeface.MONOSPACE; setTextIsSelectable(true) }
            val args = EditText(activity).apply {
                contentDescription = "Operation arguments JSON object"; setText(arguments)
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
                typeface = Typeface.MONOSPACE; minLines = 8
            }
            panel.addView(choices); panel.addView(schema); panel.addView(args)
            val editor = dialog("Advanced settings").setView(ScrollView(activity).apply { addView(form) })
                .setNegativeButton("Close", null).setPositiveButton("Inspect", null).show()
            fun selected() = rows[choices.selectedItemPosition.coerceIn(0, rows.lastIndex)]
            fun refreshOperation() {
                val row = selected()
                schema.text = "Scope: ${row.getString("scope")}\n${row.getJSONObject("inputSchema").toString(2)}"
                editor.getButton(AlertDialog.BUTTON_POSITIVE).text = if (row.getBoolean("mutates")) "Review exact change" else "Inspect"
            }
            choices.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, index: Int, itemId: Long) = refreshOperation()
                override fun onNothingSelected(parent: AdapterView<*>?) = Unit
            }
            refreshOperation()
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                if (!current()) { editor.dismiss(); return@setOnClickListener }
                val row = selected(); val mutates = row.getBoolean("mutates")
                if (mutates && !writable()) { status("Wait for this brain to finish working before changing settings."); return@setOnClickListener }
                val text = args.text.toString()
                val body = runCatching { JSONObject(text) }.getOrNull()
                if (body == null) { args.error = "Enter a complete JSON object."; return@setOnClickListener }
                val command = JSONObject().put("kind", "studio-setting").put("operation", row.getString("id"))
                    .put("action", if (mutates) "change" else "inspect").put("arguments", body)
                val index = choices.selectedItemPosition
                editor.dismiss()
                run({ gateway.prepareAccessChange(brainId, command) }) { initial ->
                    reviewResult(initial, null, {}, completed = { result ->
                        val output = TextView(activity).apply {
                            this.text = result.toString(2); typeface = Typeface.MONOSPACE; setTextIsSelectable(true); setPadding(24, 12, 24, 12)
                        }
                        present(dialog("Actual server result").setView(ScrollView(activity).apply { addView(output) })
                            .setNegativeButton("Close", null).setPositiveButton("Back to editor") { _, _ -> editAdvancedSettings(operations, index, text) }.show())
                    })
                }
            }
            present(editor)
        }

        private fun editStudioInterface(settings: MobileStudioInterfacePreferences) {
            if (!current() || !writable()) return
            val form = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 12, 24, 12) }
            form.addView(TextView(activity).apply { text = "Applies to Studio, not this companion. The selected plugin theme is unchanged." })
            fun field(title: String, values: List<String>, selected: String): () -> String {
                form.addView(TextView(activity).apply { text = title })
                val choices = Spinner(activity).apply {
                    contentDescription = title
                    adapter = ArrayAdapter(activity, android.R.layout.simple_spinner_item, values.map(::accessTitle))
                        .apply { setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
                    setSelection(values.indexOf(selected))
                }
                form.addView(choices)
                return { values.getOrNull(choices.selectedItemPosition) ?: selected }
            }
            val mode = field("Color mode", MobileStudioInterfacePreferences.modes, settings.mode)
            val palette = field("Palette", MobileStudioInterfacePreferences.palettes, settings.palette)
            val layout = field("Visual style", MobileStudioInterfacePreferences.layouts, settings.layout)
            val arrangement = field("Workspace layout", MobileStudioInterfacePreferences.arrangements, settings.arrangement)
            val notifications = CheckBox(activity).apply { text = "In-app notifications"; isChecked = settings.notificationsEnabled }
            form.addView(notifications)
            val composer = field("Composer button during replies", MobileStudioInterfacePreferences.composerActions, settings.busyComposerAction)
            val editor = dialog("Studio appearance and workspace").setView(ScrollView(activity).apply { addView(form) })
                .setNegativeButton("Cancel", null).setPositiveButton("Review and save", null).show()
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                if (!current() || !writable()) { editor.dismiss(); return@setOnClickListener }
                val draft = settings.copy(mode = mode(), palette = palette(), layout = layout(),
                    arrangement = arrangement(), notificationsEnabled = notifications.isChecked, busyComposerAction = composer())
                if (draft == settings) { status("Change a Studio preference before requesting a save."); return@setOnClickListener }
                editor.dismiss()
                request(draft.request()) { load() }
            }
            present(editor)
        }

        private fun editQuestionTimeout(settings: MobileQuestionTimeoutPreferences) {
            if (!current() || !writable()) return
            val form = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 12, 24, 12) }
            form.addView(TextView(activity).apply {
                text = "Eligible pending questions may use this policy. Explicit confirmations still require a response in Studio."
            })
            val enabled = CheckBox(activity).apply { text = "Use ordinary question timeouts"; isChecked = settings.timeoutEnabled }
            val seconds = EditText(activity).apply {
                hint = "Wait in seconds"; contentDescription = hint; inputType = InputType.TYPE_CLASS_NUMBER
                setSingleLine(true); setText(settings.timeoutSeconds.toString())
            }
            form.addView(enabled); form.addView(seconds)
            val editor = dialog("Ordinary question timeout").setView(form).setNegativeButton("Cancel", null)
                .setPositiveButton("Review and save", null).show()
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                if (!current() || !writable()) { editor.dismiss(); return@setOnClickListener }
                val duration = seconds.text.toString().toLongOrNull()
                if (duration == null || !MobileQuestionTimeoutPreferences.validWait(duration)) {
                    seconds.error = "Enter a supported positive number of seconds."; return@setOnClickListener
                }
                if (duration == settings.timeoutSeconds && enabled.isChecked == settings.timeoutEnabled) {
                    status("Change the timeout preference before requesting a save."); return@setOnClickListener
                }
                editor.dismiss()
                request(JSONObject().put("kind", "question-timeout").put("revision", settings.revision)
                    .put("timeoutEnabled", enabled.isChecked).put("timeoutSeconds", duration)) { load() }
            }
            present(editor)
        }

        private fun editMcpName(settings: MobileMcpConnectionNames, row: MobileMcpConnectionNames.Connection) {
            if (!current() || !writable()) return
            val name = EditText(activity).apply {
                hint = "New display name"; contentDescription = hint
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
                setSingleLine(true); filters = arrayOf(android.text.InputFilter.LengthFilter(120)); setText(row.label)
            }
            val connection = row.connected?.let { if (it) "\nConnected for this brain." else "\nNo live connection for this brain." } ?: ""
            val form = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL; addView(name) }
            if (row.canRequestSignIn && row.oauthRevision != null) form.addView(Button(activity).apply {
                text = "Sign in with configured MCP provider"
                setOnClickListener { startAuthentication("mcp-oauth", row.oauthRevision, row.id) }
            })
            val builder = dialog("MCP connection").setView(form)
                .setMessage("${row.scopeLabel} · ${row.id}$connection\n\nReview the old and new names here. Use plain text without paths, URLs, or credentials.")
            if (row.canRequestReconnect) builder.setNeutralButton("Reconnect in Studio") { _, _ ->
                request(JSONObject().put("kind", "mcp-connection-reconnect").put("serverId", row.id)
                    .put("revision", settings.revision)) { load() }
            }
            val editor = builder
                .setNegativeButton("Cancel", null).setPositiveButton("Request rename in Studio", null).show()
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                if (!current() || !writable()) { editor.dismiss(); return@setOnClickListener }
                val label = name.text.toString().trim()
                if (!validMcpLabel(label) || label == row.label) {
                    name.error = "Enter a different plain-text display name."; return@setOnClickListener
                }
                editor.dismiss()
                request(JSONObject().put("kind", "mcp-connection-rename").put("serverId", row.id)
                    .put("revision", settings.revision).put("label", label)) { load() }
            }
            present(editor)
        }

        private fun requestGoogleWorkspaceSignIn(saved: MobileAccessSnapshot) {
            if (!current() || !writable()) return
            val revision = saved.googleWorkspaceSignInRevision ?: return
            startAuthentication("google-workspace", revision)
        }

        private fun startAuthentication(provider: String, revision: String? = null, serverId: String? = null) {
            val body = JSONObject().put("kind", "auth-start").put("provider", provider)
            if (provider == "codex-cli") body.put("method", "device")
            if (revision != null) body.put("revision", revision)
            if (serverId != null) body.put("serverId", serverId)
            request(body, completed = { result ->
                if (result.optString("state") != "declined") showAuthentication(extractAuthentication(result))
            }) { load() }
        }

        private fun extractAuthentication(result: JSONObject): JSONObject =
            result.optJSONObject("authentication") ?: result.getJSONObject("result").getJSONObject("authentication")

        private fun showAuthentication(auth: JSONObject) {
            if (!current()) return
            val provider = auth.getString("provider")
            val authId = auth.getString("id")
            val state = auth.getString("state")
            require(provider in listOf("codex-cli", "claude-cli", "google-workspace", "mcp-oauth") && state in listOf("starting", "waiting", "complete", "cancelled", "error"))
            val pending = state in listOf("starting", "waiting")
            val form = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 12, 24, 12) }
            form.addView(TextView(activity).apply { text = "Credentials remain owned by the installed provider. Sign-in does not enable a model or grant tools." })
            form.addView(TextView(activity).apply { text = auth.toString(2); typeface = Typeface.MONOSPACE; setTextIsSelectable(true) })
            val address = (auth.opt("authUrl") as? String) ?: auth.opt("verificationUrl") as? String
            if (address != null) {
                val url = java.net.URI(address)
                val hosts = when (provider) {
                    "google-workspace" -> listOf("accounts.google.com")
                    "codex-cli" -> listOf("chatgpt.com", "auth.openai.com", "auth0.openai.com")
                    else -> listOf("claude.ai", "console.anthropic.com", "platform.claude.com", "auth.anthropic.com")
                }
                require(url.scheme == "https" && url.userInfo == null && (provider == "mcp-oauth" || url.host in hosts))
                form.addView(Button(activity).apply {
                    text = "Open official provider sign-in"
                    setOnClickListener { if (current()) activity.startActivity(android.content.Intent(android.content.Intent.ACTION_VIEW, android.net.Uri.parse(address))) }
                })
            }
            val callback = EditText(activity).apply {
                hint = if (provider == "claude-cli") "Claude authorization code" else "Complete final localhost callback URL"
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
                isSaveEnabled = false; importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
            }
            val builder = dialog("Provider sign-in · $provider").setView(ScrollView(activity).apply { addView(form) })
                .setNegativeButton(if (pending) "Close and cancel" else "Close") { _, _ ->
                    if (pending && current()) run({ gateway.prepareAccessChange(brainId, JSONObject().put("kind", "auth-cancel").put("authenticationId", authId)) }) { status("Sign-in cancelled.") }
                }.setPositiveButton("Refresh status", null)
            if (pending) builder.setNeutralButton("Cancel sign-in", null)
            val view = builder.show()
            if (pending && auth.optBoolean("callbackRequired", false)) {
                form.addView(TextView(activity).apply { text = if (provider == "claude-cli") "Paste only the single provider authorization code." else "If the final localhost page cannot load here, paste its complete address to this exact flow." })
                form.addView(callback)
                form.addView(Button(activity).apply {
                    text = "Complete this sign-in"
                    setOnClickListener {
                        val value = callback.text.toString().trim(); callback.text.clear()
                        if (!current() || value.isEmpty()) return@setOnClickListener
                        view.dismiss()
                        run({ gateway.prepareAccessChange(brainId, JSONObject().put("kind", "auth-callback")
                            .put("authenticationId", authId).put("callbackUrl", value)) }) { showAuthentication(extractAuthentication(it)) }
                    }
                })
            }
            view.setOnDismissListener { callback.text.clear() }
            view.setOnCancelListener {
                if (pending && current()) run({ gateway.prepareAccessChange(brainId, JSONObject().put("kind", "auth-cancel").put("authenticationId", authId)) }) { status("Sign-in cancelled.") }
            }
            view.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                view.dismiss(); run({ gateway.authenticationStatus(brainId, authId) }) { showAuthentication(extractAuthentication(it)) }
            }
            if (pending) view.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener {
                view.dismiss(); run({ gateway.prepareAccessChange(brainId, JSONObject().put("kind", "auth-cancel").put("authenticationId", authId)) }) {
                    showAuthentication(extractAuthentication(it))
                }
            }
            present(view)
        }

        private fun showAgentFamily(policy: MobileAgentFamilyPolicy) {
            if (!current()) return
            val builder = dialog("Agent family limits").setMessage(
                "Agent forking: ${if (policy.enabled) "On" else "Off"}\n" +
                    "Maximum simultaneous subagents: ${policy.maximum}\n" +
                    "Best Work branch override: ${if (policy.branchOverrideEnabled) "On" else "Off"}")
                .setNegativeButton("Close", null)
            if (policy.enabled && writable()) {
                builder.setNeutralButton("Disable agent forking") { _, _ ->
                    confirm("Disable agent forking for this main brain’s entire agent family? This prevents new subagents. " +
                        "Existing child agents may be suspended.", policy.change()) { load() }
                }
                if (policy.maximum > 1) builder.setPositiveButton("Lower limit") { _, _ -> editAgentFamilyLimit(policy) }
            }
            val editButton = if (policy.canConfigure && writable()) Button(activity).apply {
                text = "Edit agent family policy"
                builder.setView(this)
            } else null
            val review = builder.show()
            editButton?.setOnClickListener {
                review.dismiss()
                editAgentFamilyPolicy(policy)
            }
            present(review)
        }

        private fun editAgentFamilyPolicy(policy: MobileAgentFamilyPolicy) {
            if (!current() || !writable() || !policy.canConfigure) return
            val form = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                val pad = (20 * resources.displayMetrics.density).toInt()
                setPadding(pad, 0, pad, pad)
            }
            val forking = CheckBox(activity).apply { text = "Enable agent forking"; isChecked = policy.enabled }
            val maximumLabel = "Maximum simultaneous subagents"
            val maximumField = EditText(activity).apply {
                hint = maximumLabel; contentDescription = maximumLabel; inputType = InputType.TYPE_CLASS_NUMBER
                setSingleLine(true); setText(policy.maximum.toString())
            }
            val branchOverride = CheckBox(activity).apply { text = "Best Work branch override"; isChecked = policy.branchOverrideEnabled }
            val feedback = TextView(activity).apply { accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE }
            form.addView(forking)
            form.addView(TextView(activity).apply { text = maximumLabel })
            form.addView(maximumField)
            form.addView(branchOverride)
            form.addView(feedback)
            val editor = dialog("Edit agent family policy").setView(ScrollView(activity).apply { addView(form) })
                .setNegativeButton("Cancel", null).setPositiveButton("Review agent family policy", null).show()
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                if (!current() || !writable()) { editor.dismiss(); return@setOnClickListener }
                val maximum = maximumField.text.toString().trim().toLongOrNull()
                if (maximum == null || maximum !in 1..MobileAgentFamilyPolicy.maximumLimit) {
                    maximumField.error = "Enter a whole number from 1 to 9,007,199,254,740,991."
                    return@setOnClickListener
                }
                val enabled = forking.isChecked
                val overrideEnabled = branchOverride.isChecked
                val body = policy.configure(enabled, maximum, overrideEnabled)
                if (body == null) { feedback.text = "Change at least one setting before review."; return@setOnClickListener }
                fun onOff(value: Boolean) = if (value) "On" else "Off"
                val suspension = if ((policy.enabled && !enabled) || maximum < policy.maximum) " Existing child agents may be suspended." else ""
                editor.dismiss()
                confirm("Change the agent family policy for this main brain?\n" +
                    "Agent forking: ${onOff(policy.enabled)} → ${onOff(enabled)}\n" +
                    "Maximum simultaneous subagents: ${policy.maximum} → $maximum\n" +
                    "Best Work branch override: ${onOff(policy.branchOverrideEnabled)} → ${onOff(overrideEnabled)}\n\n" +
                    "The main brain is not counted. This does not submit a new task or bypass resource checks.$suspension", body) { load() }
            }
            present(editor)
        }

        private fun editAgentFamilyLimit(policy: MobileAgentFamilyPolicy) {
            if (!current() || !writable() || !policy.enabled || policy.maximum <= 1) return
            val range = "Enter a whole number from 1 to ${policy.maximum - 1}."
            val input = EditText(activity).apply {
                hint = "New maximum simultaneous subagents"
                contentDescription = hint
                inputType = InputType.TYPE_CLASS_NUMBER
                setSingleLine(true)
            }
            val editor = dialog("Lower agent family limit").setMessage(range).setView(input).setNegativeButton("Cancel", null)
                .setPositiveButton("Review lower limit", null).show()
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                if (!current() || !writable()) { editor.dismiss(); return@setOnClickListener }
                val maximum = input.text.toString().trim().toLongOrNull()
                if (maximum == null || !policy.canLower(maximum)) { input.error = range; return@setOnClickListener }
                editor.dismiss()
                confirm("Lower the maximum simultaneous subagents for this main brain’s entire agent family from ${policy.maximum} to $maximum? " +
                    "The main brain is not counted. Studio may suspend excess child agents.", policy.change(loweringTo = maximum)) { load() }
            }
            present(editor)
        }

        private fun editModelConnection(settings: MobileModelConnections, row: MobileModelConnections.Channel) {
            if (!current() || !writable()) return
            val form = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 12, 24, 12) }
            fun field(label: String, value: String, type: Int): EditText {
                form.addView(TextView(activity).apply { text = label })
                return EditText(activity).apply { hint = label; inputType = type; setSingleLine(true); setText(value); form.addView(this) }
            }
            form.addView(TextView(activity).apply { text = "Optional helper, not Omni’s brain. Review local/private URLs, model paths, CLI and memory reservations here. New providers and URLs start disabled." })
            val provider = Spinner(activity).apply {
                contentDescription = "Provider"
                adapter = ArrayAdapter(activity, android.R.layout.simple_spinner_item, settings.providers.map { it.label })
                    .apply { setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
                setSelection(settings.providers.indexOfFirst { it.id == row.provider })
            }
            form.addView(provider)
            val model = field("Model ID", row.model, InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS)
            val output = field("Maximum output tokens", row.maxOutputTokens.toString(), InputType.TYPE_CLASS_NUMBER)
            val cli = field("CLI executable (optional)", row.cliExecutable ?: "", InputType.TYPE_CLASS_TEXT)
            val resident = field("Local resident bytes (optional)", row.localResidentBytes?.toString() ?: "", InputType.TYPE_CLASS_NUMBER)
            val context = field("Context JSON: includeTask, includeActivity, maxCharacters (optional)", row.context?.toString() ?: "", InputType.TYPE_CLASS_TEXT)
            val endpoint = EditText(activity).apply {
                hint = "API base URL"; contentDescription = hint
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
                setSingleLine(true); setText(row.endpoint ?: ""); form.addView(this)
            }
            val enabled = CheckBox(activity).apply { text = "Enabled"; isChecked = row.enabled; form.addView(this) }
            fun selected() = settings.providers.getOrNull(provider.selectedItemPosition)
            fun moved(value: MobileModelConnections.Provider) =
                value.id != row.provider || value.custom && endpoint.text.toString().trim() != row.endpoint
            fun refresh() {
                val value = selected() ?: return
                endpoint.visibility = if (value.custom) View.VISIBLE else View.GONE
                enabled.isEnabled = !moved(value)
                if (!enabled.isEnabled) enabled.isChecked = false
            }
            provider.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, index: Int, itemId: Long) { refresh() }
                override fun onNothingSelected(parent: AdapterView<*>?) = Unit
            }
            endpoint.addTextChangedListener(object : android.text.TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) { refresh() }
                override fun afterTextChanged(s: android.text.Editable?) = Unit
            })
            refresh()
            val editor = dialog("${accessTitle(row.id)} model").setView(ScrollView(activity).apply { addView(form) })
                .setNegativeButton("Cancel", null).setPositiveButton("Review and save", null).show()
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                if (!current() || !writable()) { editor.dismiss(); return@setOnClickListener }
                val value = selected() ?: return@setOnClickListener
                val count = output.text.toString().toIntOrNull()
                if (count == null || count !in 1..65536) { output.error = "Enter 1–65,536."; return@setOnClickListener }
                val url = endpoint.text.toString().trim()
                if (value.custom && (!(url.startsWith("https://") || url.startsWith("http://")) || url.length > 2048)) {
                    endpoint.error = "Enter the HTTP(S) API base URL (local/private addresses allowed)."; return@setOnClickListener
                }
                val modelId = model.text.toString().trim()
                val active = enabled.isChecked && !moved(value)
                if (active && modelId.isEmpty()) { model.error = "Enter a valid model ID or path."; return@setOnClickListener }
                val bytes = resident.text.toString().takeIf { it.isNotBlank() }?.toLongOrNull()
                if (resident.text.isNotBlank() && (bytes == null || bytes < 0)) { resident.error = "Enter a nonnegative byte count."; return@setOnClickListener }
                val contextValue = context.text.toString().takeIf { it.isNotBlank() }?.let { runCatching { JSONObject(it) }.getOrNull() }
                if (context.text.isNotBlank() && contextValue == null) { context.error = "Enter complete context JSON."; return@setOnClickListener }
                val change = JSONObject().put("kind", "model-connection").put("channel", row.id).put("revision", settings.revision)
                    .put("provider", value.id).put("endpoint", if (value.custom) url else JSONObject.NULL)
                    .put("model", modelId).put("enabled", active).put("maxOutputTokens", count)
                if (cli.text.isNotBlank()) change.put("cliExecutable", cli.text.toString())
                if (bytes != null) change.put("localResidentBytes", bytes)
                if (contextValue != null) change.put("context", contextValue)
                editor.dismiss()
                request(change) { load() }
            }
            present(editor)
        }

        private fun editCredential(provider: MobileModelCredential) {
            if (!current() || !writable()) return
            val key = EditText(activity).apply {
                hint = "API key"
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
                imeOptions = android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
                importantForAutofill = android.view.View.IMPORTANT_FOR_AUTOFILL_NO
                isSaveEnabled = false
            }
            val endpoint = EditText(activity).apply { hint = "Optional custom/local endpoint"; setText(provider.endpoint ?: ""); setSingleLine(true) }
            val form = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL; addView(endpoint); addView(key) }
            fun scoped(body: JSONObject) = body.apply { endpoint.text.toString().trim().takeIf { it.isNotEmpty() }?.let { put("endpoint", it) } }
            val builder = dialog(provider.label).setView(form)
                .setMessage("Review saving this key here. Existing keys are never sent here.")
                .setNegativeButton("Cancel", null).setPositiveButton("Review and save", null)
            if (provider.configured && provider.canRemove) builder.setNeutralButton("Request key removal in Studio") { _, _ ->
                if (current() && writable()) {
                    key.text.clear()
                    request(scoped(JSONObject().put("kind", "model-credential-remove")
                        .put("provider", provider.provider).put("revision", provider.revision))) { load() }
                }
            }
            val editor = builder.show()
            editor.window?.addFlags(android.view.WindowManager.LayoutParams.FLAG_SECURE)
            editor.setOnDismissListener { key.text.clear() }
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                if (!current() || !writable()) { editor.dismiss(); return@setOnClickListener }
                val value = key.text.toString()
                if (value.isBlank() || value.length > 8192) { key.error = "Enter an API key."; return@setOnClickListener }
                key.text.clear(); editor.dismiss()
                request(scoped(JSONObject().put("kind", "model-credential")
                    .put("provider", provider.provider).put("revision", provider.revision).put("credential", value))) { load() }
            }
            present(editor)
        }

        private fun openPlugin(pluginId: String): Unit = run({ gateway.inspectPluginAccess(brainId, pluginId) }, ::showPlugin)

        private fun showPlugin(saved: MobilePluginAccess) {
            val plugin = saved.plugin
            val versions = saved.versions.filter { it.hash != plugin.contentSha256 }
            val options = buildList<Pair<String, () -> Unit>> {
                add("Load / export complete installed source" to {
                    run({ gateway.pluginSource(brainId, plugin.pluginId, plugin.contentSha256) }) { source ->
                        val text = TextView(activity).apply { this.text = source; typeface = Typeface.MONOSPACE; setTextIsSelectable(true) }
                        present(dialog("Complete installed package").setView(ScrollView(activity).apply { addView(text) })
                            .setNegativeButton("Close", null).setNeutralButton("Share / export") { _, _ ->
                                activity.startActivity(android.content.Intent.createChooser(android.content.Intent(android.content.Intent.ACTION_SEND)
                                    .setType("application/json").putExtra(android.content.Intent.EXTRA_TEXT, source), "Export plugin package"))
                            }.setPositiveButton("Edit new version") { _, _ -> editDraft(source, plugin) }.show())
                    }
                })
                saved.pluginDraftTemplate?.let { template -> add("Draft a new version" to { editDraft(template, plugin) }) }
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
            if (options.isEmpty()) builder.setMessage("This package cannot pass the current activation safety gate.")
            else builder.setItems(options.map { it.first }.toTypedArray()) { _, index -> if (current()) options[index].second() }
            present(builder.show())
        }

        private fun editDraft(template: String, plugin: MobilePluginRow?) {
            if (!current() || !writable()) return
            val form = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                val pad = (20 * resources.displayMetrics.density).toInt()
                setPadding(pad, pad, pad, pad)
            }
            val note = TextView(activity).apply {
                text = (if (plugin == null) "Edit the starter or paste a complete package. " else
                    "Enter a new version and the complete source. ") +
                    "Paste complete JSON including native backend/application/training source. Review every server page here; saving does not activate code."
            }
            val source = EditText(activity).apply {
                setText(template); contentDescription = "Plugin package JSON"
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
                typeface = Typeface.MONOSPACE; minLines = 8; maxLines = 14
            }
            val feedback = TextView(activity).apply { accessibilityLiveRegion = android.view.View.ACCESSIBILITY_LIVE_REGION_POLITE }
            form.addView(note); form.addView(source); form.addView(feedback)
            val review = dialog(if (plugin == null) "Draft a plugin" else "Draft a new version of ${plugin.label}")
                .setView(ScrollView(activity).apply { addView(form) }).setNegativeButton("Close", null)
                .setPositiveButton("Review and save", null).show()
            val submit = review.getButton(AlertDialog.BUTTON_POSITIVE)
            val close = review.getButton(AlertDialog.BUTTON_NEGATIVE)
            submit.setOnClickListener {
                if (!current() || !writable()) return@setOnClickListener
                val text = source.text.toString()
                if (text.isBlank()) { source.error = "Enter the complete plugin JSON."; return@setOnClickListener }
                val body = JSONObject().put("kind", "plugin-draft").put("source", text).put("target", plugin?.target() ?: JSONObject.NULL)
                review.dismiss()
                request(body, onDecline = { editDraft(text, plugin) }) {
                    status("Studio saved the draft. No code was activated.")
                    if (plugin == null) load() else openPlugin(plugin.pluginId)
                }
            }
            present(review)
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
                .setNegativeButton("Cancel", null).setPositiveButton("Review here") { _, _ ->
                    val body = saved.request(enabled.isChecked, capabilities.map { it.isChecked },
                        tools.map { accessLevels[it.selectedItemPosition] })
                    request(body) { openPlugin(saved.plugin.pluginId) }
                }.show())
        }

        private fun confirm(text: String, body: JSONObject, refresh: () -> Unit) {
            if (!current()) return
            present(dialog("Request access change").setMessage("$text\n\nReview the full server detail here before approving.")
                .setNegativeButton("Cancel", null).setPositiveButton("Review here") { _, _ -> request(body, refresh = refresh) }.show())
        }

        private fun request(body: JSONObject, onDecline: (() -> Unit)? = null, completed: ((JSONObject) -> Unit)? = null, refresh: () -> Unit) {
            if (!current() || !writable()) return
            status("Preparing the exact change for review here.")
            run({ gateway.prepareAccessChange(brainId, body) }) { result -> reviewResult(result, onDecline, refresh, completed) }
        }

        private fun reviewResult(result: JSONObject, onDecline: (() -> Unit)?, refresh: () -> Unit, completed: ((JSONObject) -> Unit)? = null) {
            if (!current()) return
            when (result.getString("state")) {
                "applied", "inspected" -> { status(if (result.getString("state") == "inspected") "Inspection returned." else "Studio applied the approved change."); if (completed != null) completed(result) else refresh() }
                "declined" -> { status("Change declined or review expired."); if (completed != null) completed(result) else if (onDecline != null) onDecline() else refresh() }
                "review-required" -> {
                    if (!writable()) return
                    val page = result.getJSONObject("review")
                    val reviewId = page.getString("id")
                    val hash = page.getString("pageSha256")
                    val index = page.getInt("page"); val count = page.getInt("pageCount")
                    require(reviewId.isNotEmpty() && exactHash.matches(hash) && index in 1..count && page.getString("scope") in listOf("brain", "installation"))
                    val text = TextView(activity).apply { this.text = page.getString("detail"); setTextIsSelectable(true); typeface = Typeface.MONOSPACE; setPadding(24, 12, 24, 12) }
                    fun answer(confirmed: Boolean) {
                        if (!current() || !writable()) return
                        run({ gateway.prepareAccessChange(brainId, JSONObject().put("kind", "confirm-review")
                            .put("reviewId", reviewId).put("pageSha256", hash).put("confirmed", confirmed)) }) {
                            reviewResult(it, onDecline, refresh, completed)
                        }
                    }
                    present(dialog("Review page $index of $count · ${page.getString("scope")}")
                        .setView(ScrollView(activity).apply { addView(text) }).setCancelable(false)
                        .setNegativeButton("Decline change") { _, _ -> answer(false) }
                        .setPositiveButton("Approve this exact page") { _, _ -> answer(true) }.show())
                }
            }
        }
    }
}
