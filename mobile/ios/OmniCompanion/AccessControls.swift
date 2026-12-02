import SwiftUI

struct MobileAccessControlsView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @State private var snapshot: MobileAccessSnapshot?
    @State private var levels: [String: MobileAccessLevel] = [:]
    @State private var request: MobileAccessChange?
    @State private var loadID = UUID()
    @State private var snapshotReviewID: UUID?
    @State private var working = false
    @State private var note: String?
    @State private var providerDraft: MobileModelCredential?
    @State private var newCredential = ""
    @State private var googleWorkspaceReview: GoogleWorkspaceReview?
    @State private var confirmingGoogleWorkspace = false

    private struct GoogleWorkspaceReview {
        let brainID: String
        let brainName: String
        let loadID: UUID
        let revision: String
    }

    private var canReviewCurrentAccess: Bool {
        !working && snapshotReviewID == loadID && model.isPaired && model.selectedBrainID == brainID && snapshot?.brainId == brainID
    }

    var body: some View {
        List {
            Section {
                Text("Approve each change in the Studio window. Trusted native modules are managed in Studio.")
                    .font(.footnote)
                if let note { Text(verbatim: note).foregroundStyle(.secondary) }
                if working { ProgressView() }
                Button("Refresh") { submit(nil) }.disabled(working)
            }
            if let snapshot {
                if let acceleration = snapshot.acceleration, acceleration.revision > 0 {
                    Section(acceleration.enabled ? "Acceleration · On" : "Acceleration · Off") {
                        Button(acceleration.enabled ? "Turn acceleration off in Studio" : "Turn acceleration on in Studio") {
                            submit(.acceleration(revision: acceleration.revision, enabled: !acceleration.enabled))
                        }
                    }.disabled(working)
                }
                if let family = snapshot.agentFamily {
                    MobileAgentFamilyAccessView(policy: family, working: working || model.isChatting || model.isLearning) { submit($0) }
                        .id("\(loadID)-\(family.policyRevision)-\(family.configSha256)")
                }
                if let settings = snapshot.studioInterface {
                    NavigationLink("Edit Studio appearance and workspace") {
                        MobileStudioInterfaceView(settings: settings) { draft in
                            guard canReviewCurrentAccess, self.snapshot?.studioInterface?.revision == settings.revision else { return false }
                            submit(.studioInterface(draft))
                            return true
                        }
                    }.disabled(!canReviewCurrentAccess)
                }
                if let settings = snapshot.questionTimeout {
                    NavigationLink("Edit ordinary question timeout") {
                        MobileQuestionTimeoutView(settings: settings) { enabled, seconds in
                            guard canReviewCurrentAccess, self.snapshot?.questionTimeout?.revision == settings.revision else { return false }
                            submit(.questionTimeout(revision: settings.revision, enabled: enabled, seconds: seconds))
                            return true
                        }
                    }.disabled(!canReviewCurrentAccess)
                }
                if let settings = snapshot.modelConnections, !settings.channels.isEmpty {
                    Section("Model connections") {
                        ForEach(settings.channels) { row in
                            NavigationLink {
                                MobileModelConnectionView(settings: settings, row: row) { change in submit(change) }
                            } label: {
                                Text(verbatim: row.channel.capitalized + " · " + row.label)
                            }
                        }
                    }.disabled(working)
                }
                if let credentials = snapshot.modelCredentials, !credentials.isEmpty {
                    Section("Model provider keys") {
                        ForEach(credentials) { row in
                            Button(row.label + (row.configured ? " · Replace key" : " · Save key")) {
                                newCredential = ""; providerDraft = row
                            }
                        }
                    }.disabled(working)
                }
                if let workspace = snapshot.googleWorkspaceSignIn {
                    Section("Google Workspace") {
                        Button("Request Google Workspace sign-in in Studio") {
                            guard canReviewCurrentAccess else { return }
                            googleWorkspaceReview = GoogleWorkspaceReview(brainID: snapshot.brainId, brainName: model.selectedBrainName,
                                loadID: loadID, revision: workspace.revision)
                            confirmingGoogleWorkspace = true
                        }.disabled(!canReviewGoogleWorkspace)
                    }
                }
                if let names = snapshot.mcpConnectionNames, !names.servers.isEmpty {
                    Section("MCP connection names") {
                        ForEach(names.servers) { row in
                            NavigationLink {
                                MobileMcpRenameView(connection: row, request: { label in
                                    guard canReviewCurrentAccess, self.snapshot?.mcpConnectionNames?.revision == names.revision else { return false }
                                    submit(.renameMcpConnection(serverID: row.id, revision: names.revision, label: label))
                                    return true
                                }, reconnect: {
                                    guard canReviewCurrentAccess, self.snapshot?.mcpConnectionNames?.revision == names.revision else { return false }
                                    submit(.reconnectMcpConnection(serverID: row.id, revision: names.revision))
                                    return true
                                })
                            } label: {
                                VStack(alignment: .leading) {
                                    Text(verbatim: row.label)
                                    Text(verbatim: row.scopeLabel).font(.caption)
                                }
                            }
                        }
                    }.disabled(!canReviewCurrentAccess)
                }
                Section("Installed plugins") {
                    if let template = usableDraftTemplate(snapshot.pluginDraftTemplate) {
                        NavigationLink("Draft a plugin") { MobilePluginDraftView(brainID: brainID, template: template) }
                    }
                    if snapshot.plugins.isEmpty { Text("No installed plugins on this Studio host.") }
                    ForEach(snapshot.plugins) { plugin in
                        NavigationLink {
                            MobilePluginAccessView(brainID: brainID, pluginID: plugin.id)
                        } label: {
                            VStack(alignment: .leading) {
                                Text(verbatim: plugin.label)
                                Text(verbatim: plugin.version + (plugin.enabled ? " · Enabled" : " · Disabled")).font(.caption)
                            }
                        }
                    }
                }.disabled(working)
                Section("This brain’s tool permissions") {
                    ForEach(snapshot.permissions) { tool in
                        VStack(alignment: .leading) {
                            accessLevelPicker(tool, selection: Binding(get: { levels[tool.id] ?? tool.level },
                                set: { levels[tool.id] = $0 }))
                            if let chosen = levels[tool.id], chosen != tool.level {
                                Button("Request change in Studio") { submit(.permission(toolID: tool.id, level: chosen, revision: snapshot.policyRevision)) }
                            }
                        }
                    }
                }.disabled(working)
            }
        }
        .navigationTitle("Plugins and permissions")
        .task(id: loadID) { await refresh() }
        .onChange(of: loadID) { _ in dismissGoogleWorkspaceReview() }
        .onChange(of: model.selectedBrainID) { _ in dismissGoogleWorkspaceReview() }
        .confirmationDialog("Open Google Workspace sign-in on Studio?", isPresented: $confirmingGoogleWorkspace,
            titleVisibility: .visible, presenting: googleWorkspaceReview) { review in
            Button("Request in Studio") {
                guard canReviewCurrentAccess, review.brainID == brainID, review.loadID == loadID,
                      let change = snapshot?.googleWorkspaceSignInChange(brainID: review.brainID, revision: review.revision) else { return }
                dismissGoogleWorkspaceReview()
                submit(change)
            }
            Button("Cancel", role: .cancel) { dismissGoogleWorkspaceReview() }
        } message: { review in
            Text(verbatim: "Request from “\(review.brainName)”. Google Workspace uses one shared account for this Studio installation. Approve the request in Studio, then complete Google consent in Studio’s browser. The companion receives no credentials or sign-in links. Tool permissions are unchanged.")
        }
        .sheet(item: $providerDraft, onDismiss: { newCredential = "" }) { row in
            NavigationStack {
                Form {
                    Text("Studio must approve this change. Existing keys are never sent here, and saving does not enable a model.")
                    SecureField("API key", text: $newCredential).textInputAutocapitalization(.never).autocorrectionDisabled()
                    Button("Request save in Studio") {
                        let value = newCredential
                        newCredential = ""; providerDraft = nil
                        submit(.modelCredential(row, value))
                    }.disabled(newCredential.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || newCredential.utf8.count > 8192)
                    if row.configured && row.canRemove == true {
                        Button("Request key removal in Studio", role: .destructive) {
                            newCredential = ""; providerDraft = nil
                            submit(.removeModelCredential(row))
                        }
                    }
                }
                .navigationTitle(row.label)
                .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Cancel") { providerDraft = nil } } }
            }
        }
    }

    private func dismissGoogleWorkspaceReview() { confirmingGoogleWorkspace = false; googleWorkspaceReview = nil }

    private func submit(_ change: MobileAccessChange?) { request = change; loadID = UUID() }

    private func refresh() async {
        working = true
        note = nil
        defer { if !Task.isCancelled { working = false } }
        let generation = loadID
        let change = request
        request = nil
        do {
            if let request = change {
                let opensGoogleConsent: Bool
                if case .googleWorkspaceSignIn = request { opensGoogleConsent = true } else { opensGoogleConsent = false }
                note = opensGoogleConsent ? "Approve Google Workspace sign-in in Studio within 45 seconds."
                    : "Review this exact change in Studio within 45 seconds."
                let approved = try await model.withCompanionAccess(brainID: brainID) { try await $0.requestAccessChange(brainID: brainID, change: request) }
                guard generation == loadID else { return }
                if opensGoogleConsent {
                    note = approved ? "Studio opened Google Workspace consent. Complete sign-in there."
                        : "Studio declined the sign-in request or the review expired."
                } else {
                    note = approved ? "Studio applied the approved change." : "Studio declined the change or the review expired."
                }
            }
            let saved = try await model.withCompanionAccess(brainID: brainID) { try await $0.inspectAccess(brainID: brainID) }
            guard generation == loadID else { return }
            snapshot = saved
            snapshotReviewID = generation
            levels.removeAll()
        } catch {
            if generation == loadID, !Task.isCancelled { note = error.localizedDescription; snapshot = nil; snapshotReviewID = nil }
        }
    }
}

private struct MobileMcpRenameView: View {
    @Environment(\.dismiss) private var dismiss
    let connection: MobileMcpConnectionNames.Connection
    let request: (String) -> Bool
    let reconnect: () -> Bool
    @State private var name: String
    @State private var stale = false

    init(connection: MobileMcpConnectionNames.Connection, request: @escaping (String) -> Bool, reconnect: @escaping () -> Bool) {
        self.connection = connection
        self.request = request
        self.reconnect = reconnect
        _name = State(initialValue: connection.label)
    }

    var body: some View {
        let label = name.trimmingCharacters(in: .whitespacesAndNewlines)
        Form {
            Text(verbatim: "\(connection.scopeLabel) · \(connection.id)")
            if let connected = connection.connected {
                Text(connected ? "Connected for this brain." : "No live connection for this brain.")
            }
            if connection.canRequestReconnect == true {
                Button("Request reconnect in Studio") {
                    if reconnect() { dismiss() } else { stale = true }
                }.disabled(stale)
                Text("Studio reviews the configured endpoint. Reconnecting does not sign in or run tools.").font(.footnote)
            }
            Text("Studio reviews the old and new names. Use plain text without paths, URLs, or credentials.")
                .font(.footnote)
            TextField("New display name", text: $name).textInputAutocapitalization(.never).autocorrectionDisabled()
            Button("Request rename in Studio") {
                if request(label) { dismiss() } else { stale = true }
            }.disabled(stale || label == connection.label || !MobileMcpConnectionNames.validLabel(label))
            if stale { Text("The Studio selection changed. Go back and refresh before trying again.") }
        }
        .navigationTitle("MCP connection")
    }
}

private struct MobileStudioInterfaceView: View {
    @Environment(\.dismiss) private var dismiss
    let settings: MobileStudioInterfacePreferences
    let request: (MobileStudioInterfacePreferences) -> Bool
    @State private var draft: MobileStudioInterfacePreferences
    @State private var stale = false

    init(settings: MobileStudioInterfacePreferences, request: @escaping (MobileStudioInterfacePreferences) -> Bool) {
        self.settings = settings
        self.request = request
        _draft = State(initialValue: settings)
    }

    var body: some View {
        Form {
            Text("Applies to Studio, not this companion. The selected plugin theme is unchanged.").font(.footnote)
            picker("Color mode", MobileStudioInterfacePreferences.modes, $draft.mode)
            picker("Palette", MobileStudioInterfacePreferences.palettes, $draft.palette)
            picker("Visual style", MobileStudioInterfacePreferences.layouts, $draft.layout)
            picker("Workspace layout", MobileStudioInterfacePreferences.arrangements, $draft.arrangement)
            Toggle("In-app notifications", isOn: $draft.notificationsEnabled)
            picker("Composer button during replies", MobileStudioInterfacePreferences.composerActions, $draft.busyComposerAction)
            Button("Request save in Studio") { if request(draft) { dismiss() } else { stale = true } }
                .disabled(stale || draft == settings || !draft.valid)
            if stale { Text("The Studio settings changed. Go back and refresh.") }
        }
        .navigationTitle("Studio appearance")
    }

    private func picker(_ label: String, _ options: [String], _ selection: Binding<String>) -> some View {
        Picker(label, selection: selection) {
            ForEach(options, id: \.self) { option in Text(verbatim: option.capitalized).tag(option) }
        }
    }
}

private struct MobileQuestionTimeoutView: View {
    @Environment(\.dismiss) private var dismiss
    let settings: MobileQuestionTimeoutPreferences
    let request: (Bool, Int) -> Bool
    @State private var enabled: Bool
    @State private var secondsText: String
    @State private var stale = false

    init(settings: MobileQuestionTimeoutPreferences, request: @escaping (Bool, Int) -> Bool) {
        self.settings = settings
        self.request = request
        _enabled = State(initialValue: settings.timeoutEnabled)
        _secondsText = State(initialValue: String(settings.timeoutSeconds))
    }

    var body: some View {
        let seconds = Int(secondsText).flatMap { MobileQuestionTimeoutPreferences.validWait($0) ? $0 : nil }
        Form {
            Text("Eligible pending questions may use this policy. Explicit confirmations still require a response in Studio.").font(.footnote)
            Toggle("Use ordinary question timeouts", isOn: $enabled)
            TextField("Wait in seconds", text: $secondsText).keyboardType(.numberPad)
            Button("Request save in Studio") {
                if let seconds {
                    if request(enabled, seconds) { dismiss() } else { stale = true }
                }
            }.disabled(stale || seconds == nil || (seconds == settings.timeoutSeconds && enabled == settings.timeoutEnabled))
            if stale { Text("The Studio settings changed. Go back and refresh.") }
        }
        .navigationTitle("Ordinary question timeout")
    }
}

private struct MobileAgentFamilyAccessView: View {
    let policy: MobileAgentFamilyPolicy
    let working: Bool
    let submit: (MobileAccessChange) -> Void
    @State private var newMaximum = ""
    @State private var configuredForking: Bool
    @State private var configuredMaximum: String
    @State private var configuredBranchOverride: Bool
    @State private var pending: Review?
    @State private var confirming = false

    private struct Review {
        let change: MobileAccessChange
        let preview: String
        let disabling: Bool
    }

    init(policy: MobileAgentFamilyPolicy, working: Bool, submit: @escaping (MobileAccessChange) -> Void) {
        self.policy = policy
        self.working = working
        self.submit = submit
        _configuredForking = State(initialValue: policy.enabled)
        _configuredMaximum = State(initialValue: String(policy.maximum))
        _configuredBranchOverride = State(initialValue: policy.branchOverrideEnabled)
    }

    private var configurationReview: Review? {
        guard let maximum = Int(configuredMaximum.trimmingCharacters(in: .whitespacesAndNewlines)),
              let change = policy.configure(enabled: configuredForking, maximum: maximum,
                  branchOverrideEnabled: configuredBranchOverride) else { return nil }
        func onOff(_ value: Bool) -> String { value ? "On" : "Off" }
        let disabling = policy.enabled && !configuredForking
        let suspension = disabling || maximum < policy.maximum ? " Existing child agents may be suspended." : ""
        let preview = """
            Change the agent family policy for this main brain?
            Agent forking: \(onOff(policy.enabled)) → \(onOff(configuredForking))
            Maximum simultaneous subagents: \(policy.maximum) → \(maximum)
            Best Work branch override: \(onOff(policy.branchOverrideEnabled)) → \(onOff(configuredBranchOverride))

            The main brain is not counted. This does not submit a new task or bypass resource checks.\(suspension)
            """
        return Review(change: change, preview: preview, disabling: disabling)
    }

    var body: some View {
        Section("Agent family limits") {
            LabeledContent("Agent forking", value: policy.enabled ? "On" : "Off")
            LabeledContent("Maximum simultaneous subagents", value: String(policy.maximum))
            LabeledContent("Best Work branch override", value: policy.branchOverrideEnabled ? "On" : "Off")
            if policy.enabled {
                if policy.maximum > 1 {
                    TextField("New maximum simultaneous subagents", text: $newMaximum).keyboardType(.numberPad)
                    let maximum = Int(newMaximum) ?? 0
                    let change = policy.change(loweringTo: maximum)
                    Button("Review lower agent limit") {
                        if let change {
                            pending = Review(change: change,
                                preview: "Lower the maximum simultaneous subagents for this main brain’s entire agent family from \(policy.maximum) to \(maximum)? The main brain is not counted. Studio may suspend excess child agents.", disabling: false)
                            confirming = true
                        }
                    }.disabled(change == nil)
                }
                Button("Review disabling agent forking", role: .destructive) {
                    if let change = policy.change() {
                        pending = Review(change: change,
                            preview: "Disable agent forking for this main brain’s entire agent family? This prevents new subagents. Existing child agents may be suspended.", disabling: true)
                        confirming = true
                    }
                }
            }
            if policy.canConfigure == true {
                DisclosureGroup("Edit agent family policy") {
                    Toggle("Enable agent forking", isOn: $configuredForking)
                    TextField("Maximum simultaneous subagents", text: $configuredMaximum).keyboardType(.numberPad)
                    Toggle("Best Work branch override", isOn: $configuredBranchOverride)
                    Text("Enter a whole number from 1 to 9,007,199,254,740,991.").font(.footnote).foregroundStyle(.secondary)
                    let review = configurationReview
                    Button("Review agent family policy") {
                        if let review { pending = review; confirming = true }
                    }.disabled(review == nil)
                }
            }
        }
        .disabled(working)
        .confirmationDialog("Request agent family change", isPresented: $confirming, titleVisibility: .visible, presenting: pending) { review in
            Button("Review in Studio", role: review.disabling ? .destructive : nil) {
                if !working { submit(review.change) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { review in
            Text(verbatim: review.preview + "\n\nStudio must approve this exact change.")
        }
    }
}

private struct MobileModelConnectionView: View {
    @Environment(\.dismiss) private var dismiss
    let settings: MobileModelConnections
    let row: MobileModelConnections.Channel
    let save: (MobileAccessChange) -> Void
    @State private var provider: String
    @State private var endpoint: String
    @State private var model: String
    @State private var output: String
    @State private var enabled: Bool

    init(settings: MobileModelConnections, row: MobileModelConnections.Channel, save: @escaping (MobileAccessChange) -> Void) {
        self.settings = settings; self.row = row; self.save = save
        _provider = State(initialValue: row.provider); _endpoint = State(initialValue: row.endpoint ?? "")
        _model = State(initialValue: row.model); _output = State(initialValue: String(row.maxOutputTokens))
        _enabled = State(initialValue: row.enabled)
    }

    private var custom: Bool { settings.providers.first { $0.provider == provider }?.endpointMode == "public-https" }
    private var cleanEndpoint: String { endpoint.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var cleanModel: String { model.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var moved: Bool { provider != row.provider || custom && cleanEndpoint != row.endpoint }
    private var ready: Bool {
        guard settings.providers.contains(where: { $0.provider == provider }), let count = Int(output),
              (1...65536).contains(count), cleanModel.utf8.count <= 200 else { return false }
        return (!custom || (cleanEndpoint.hasPrefix("https://") && cleanEndpoint.utf8.count <= 2048)) &&
            (moved || !enabled || !cleanModel.isEmpty)
    }

    var body: some View {
        Form {
            Text("A new provider or URL starts disabled. Set local server addresses, sign-in, and RAM reservations in Studio.")
            Picker("Provider", selection: $provider) {
                ForEach(settings.providers) { item in Text(verbatim: item.label).tag(item.provider) }
            }
            if custom {
                TextField("API base URL", text: $endpoint).keyboardType(.URL)
                    .textInputAutocapitalization(.never).autocorrectionDisabled()
            }
            TextField("Model ID", text: $model).textInputAutocapitalization(.never).autocorrectionDisabled()
            TextField("Maximum output tokens", text: $output).keyboardType(.numberPad)
            Toggle("Enabled", isOn: Binding(get: { !moved && enabled }, set: { enabled = $0 })).disabled(moved)
            Button("Request save in Studio") {
                guard ready, let count = Int(output) else { return }
                save(.modelConnection(channel: row.channel, revision: settings.revision, provider: provider,
                    endpoint: custom ? cleanEndpoint : nil, model: cleanModel, enabled: !moved && enabled, maxOutputTokens: count))
                dismiss()
            }.disabled(!ready)
        }.navigationTitle(row.channel.capitalized + " model")
    }
}

private struct MobilePluginAccessView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    let pluginID: String
    @State private var detail: MobilePluginAccess?
    @State private var enabled = false
    @State private var caps: [String: Bool] = [:]
    @State private var levels: [String: MobileAccessLevel] = [:]
    @State private var request: MobileAccessChange?
    @State private var loadID = UUID()
    @State private var working = false
    @State private var note: String?

    var body: some View {
        List {
            if let note { Text(verbatim: note).foregroundStyle(.secondary) }
            if working { ProgressView() }
            Button("Refresh") { submit(nil) }.disabled(working)
            if let detail {
                Section("Installation") {
                    Text(verbatim: detail.plugin.version + " · " + detail.plugin.contentSha256).font(.caption)
                    if let template = usableDraftTemplate(detail.pluginDraftTemplate) {
                        NavigationLink("Draft a new version") {
                            MobilePluginDraftView(brainID: brainID, template: template, target: detail.plugin)
                        }
                    }
                    if detail.plugin.enabled || detail.canEnableGlobally {
                        Button(detail.plugin.enabled ? "Request disable for all brains" : "Request enable on Studio") {
                            submit(.global(detail.plugin, !detail.plugin.enabled))
                        }
                    } else {
                        Text("Enable this plugin using Studio’s local native-module controls.")
                    }
                    ForEach(detail.versions.filter { $0.contentSha256 != detail.plugin.contentSha256 }) { version in
                        Button("Request version \(version.version) (starts disabled)") { submit(.version(detail.plugin, version)) }
                    }
                }.disabled(working)
                Section("This brain") {
                    if detail.plugin.enabled && detail.canEnableGlobally {
                        Toggle("Enabled for this brain", isOn: $enabled)
                        ForEach(detail.capabilities) { capability in
                            Toggle(isOn: Binding(get: { caps[capability.id] ?? false }, set: { caps[capability.id] = $0 })) {
                                Text(verbatim: capability.toolId + ": " + capability.actions.joined(separator: ", "))
                            }
                        }
                        ForEach(detail.tools) { tool in
                            accessLevelPicker(tool, selection: Binding(get: { levels[tool.id] ?? .off }, set: { levels[tool.id] = $0 }))
                        }
                        Button("Request per-brain access change") { submit(.instance(detail, enabled: enabled, capabilities: caps, tools: levels)) }
                    } else {
                        Text(detail.canEnableGlobally ? "Enable the installed version before granting access." : "Grant access using Studio’s local native-module controls.")
                        if detail.instanceEnabled {
                            Button("Request disable for this brain") { submit(.instance(detail, enabled: false, capabilities: caps, tools: levels)) }
                        }
                    }
                }.disabled(working)
            }
        }
        .navigationTitle(detail?.plugin.label ?? "Plugin access")
        .task(id: loadID) { await refresh() }
    }

    private func submit(_ change: MobileAccessChange?) { request = change; loadID = UUID() }

    private func refresh() async {
        working = true
        note = nil
        defer { if !Task.isCancelled { working = false } }
        let change = request
        request = nil
        do {
            if let request = change {
                note = "Review this exact change in Studio within 45 seconds."
                let approved = try await model.withCompanionAccess(brainID: brainID) { try await $0.requestAccessChange(brainID: brainID, change: request) }
                note = approved ? "Studio applied the approved change." : "Studio declined the change or the review expired."
            }
            let saved = try await model.withCompanionAccess(brainID: brainID) { try await $0.inspectPluginAccess(brainID: brainID, pluginID: pluginID) }
            detail = saved
            enabled = saved.instanceEnabled
            caps = Dictionary(uniqueKeysWithValues: saved.capabilities.map { ($0.toolId, $0.enabled) })
            levels = Dictionary(uniqueKeysWithValues: saved.tools.map { ($0.toolId, $0.level) })
        } catch {
            if !Task.isCancelled { note = error.localizedDescription; detail = nil }
        }
    }
}

private func usableDraftTemplate(_ value: String?) -> String? {
    guard let value, (1...4096).contains(value.utf8.count) else { return nil }
    return value
}

private struct MobilePluginDraftView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    let target: MobileAccessPlugin?
    @State private var source: String
    @State private var request: String?
    @State private var sendID = UUID()
    @State private var working = false
    @State private var saved = false
    @State private var note: String?

    init(brainID: String, template: String, target: MobileAccessPlugin? = nil) {
        self.brainID = brainID; self.target = target; _source = State(initialValue: template)
    }

    var body: some View {
        Form {
            Section("Plugin package JSON") {
                Text(target == nil ? "Edit the starter or paste a complete package." :
                    "Enter a new version and the complete source; the installed source is not downloaded.")
                    .font(.footnote)
                TextEditor(text: $source).font(.system(.body, design: .monospaced))
                    .textInputAutocapitalization(.never).autocorrectionDisabled()
                    .frame(minHeight: 260).accessibilityLabel("Plugin package JSON").disabled(working || saved)
                Text("Use small text packages without credentials. For larger packages, binary parsers, or trusted modules, use Studio’s plugin maker.")
                    .font(.footnote)
            }
            if let note { Text(verbatim: note).foregroundStyle(.secondary) }
            Button("Request save in Studio") {
                request = source; sendID = UUID()
            }.disabled(working || saved || source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .navigationTitle(target == nil ? "Draft a plugin" : "Draft a new version")
        .task(id: sendID) { await submit() }
    }

    private func submit() async {
        guard let source = request else { return }
        request = nil; working = true
        defer { working = false }
        note = "Review the complete source in Studio within 45 seconds. Saving does not activate code."
        let brainID = self.brainID
        let change = MobileAccessChange.pluginDraft(source: source, target: target)
        do {
            saved = try await model.withCompanionAccess(brainID: brainID) { try await $0.requestAccessChange(brainID: brainID, change: change) }
            note = saved ? "Studio saved the draft. No code was activated." : "Studio declined the change or the review expired."
        } catch {
            if !Task.isCancelled { note = error.localizedDescription }
        }
    }
}

private func accessLevelPicker(_ tool: MobileAccessTool, selection: Binding<MobileAccessLevel>) -> some View {
    Picker(selection: selection) {
        ForEach(MobileAccessLevel.allCases, id: \.self) { level in Text(level.rawValue.capitalized).tag(level) }
    } label: {
        VStack(alignment: .leading) {
            Text(verbatim: tool.label)
            Text(verbatim: tool.toolId).font(.caption).foregroundStyle(.secondary)
        }
    }
}
