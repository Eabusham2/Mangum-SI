import SwiftUI

@MainActor
private final class CompanionAccessReview: ObservableObject {
    @Published var page: MobileAccessReviewPage?
    private var answer: CheckedContinuation<Bool, Never>?
    func present(_ page: MobileAccessReviewPage) async -> Bool {
        if Task.isCancelled { return false }
        return await withCheckedContinuation { continuation in
            answer?.resume(returning: false)
            answer = continuation; self.page = page
        }
    }
    func finish(_ approved: Bool) { page = nil; let pending = answer; answer = nil; pending?.resume(returning: approved) }
}

private struct CompanionAccessReviewSheet: ViewModifier {
    @ObservedObject var review: CompanionAccessReview
    func body(content: Content) -> some View {
        content.sheet(isPresented: Binding(get: { review.page != nil }, set: { if !$0 { review.finish(false) } })) {
            if let page = review.page {
                NavigationStack {
                    VStack {
                        Text(page.scope == "installation" ? "This Studio installation" : "This brain")
                        ScrollView { Text(verbatim: page.detail).font(.system(.body, design: .monospaced))
                            .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding() }
                        HStack {
                            Button("Decline change", role: .destructive) { review.finish(false) }
                            Spacer()
                            Button("Approve this exact page") { review.finish(true) }
                        }.padding()
                    }.navigationTitle("Page \(page.page) of \(page.pageCount)")
                }.interactiveDismissDisabled()
            }
        }.onDisappear { review.finish(false) }
    }
}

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
    @StateObject private var accessReview = CompanionAccessReview()
    @State private var credentialEndpoint = ""

    private var canReviewCurrentAccess: Bool {
        !working && snapshotReviewID == loadID && model.isPaired && model.selectedBrainID == brainID && snapshot?.brainId == brainID
    }

    var body: some View {
        List {
            Section {
                Text("Review every exact server page here before a change is applied. Native modules use the same activation safety gate.")
                    .font(.footnote)
                if let note { Text(verbatim: note).foregroundStyle(.secondary) }
                if working { ProgressView() }
                Button("Refresh") { submit(nil) }.disabled(working)
                NavigationLink("Advanced settings") { MobileAdvancedSettingsView(brainID: brainID) }.disabled(working)
                ForEach(["codex-cli", "claude-cli"], id: \.self) { provider in
                    NavigationLink("Sign in with " + provider) { MobileAuthenticationView(brainID: brainID, provider: provider, revision: nil) }.disabled(working)
                }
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
                                newCredential = ""; credentialEndpoint = row.endpoint ?? ""; providerDraft = row
                            }
                        }
                    }.disabled(working)
                }
                if let workspace = snapshot.googleWorkspaceSignIn {
                    Section("Google Workspace") {
                        NavigationLink("Sign in with Google Workspace") {
                            MobileAuthenticationView(brainID: brainID, provider: "google-workspace", revision: workspace.revision)
                        }.disabled(!canReviewCurrentAccess)
                    }
                }
                if let names = snapshot.mcpConnectionNames, !names.servers.isEmpty {
                    Section("MCP connection names") {
                        ForEach(names.servers) { row in
                            NavigationLink {
                                MobileMcpRenameView(brainID: brainID, connection: row, request: { label in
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
                                Button("Review change here") { submit(.permission(toolID: tool.id, level: chosen, revision: snapshot.policyRevision)) }
                            }
                        }
                    }
                }.disabled(working)
            }
        }
        .navigationTitle("Plugins and permissions")
        .modifier(CompanionAccessReviewSheet(review: accessReview))
        .onChange(of: model.selectedBrainID) { _ in accessReview.finish(false) }
        .task(id: loadID) { await refresh() }
        .sheet(item: $providerDraft, onDismiss: { newCredential = "" }) { row in
            NavigationStack {
                Form {
                    Text("Review this change here. Existing keys are never sent here, and saving does not enable a model.")
                    TextField("Optional custom/local endpoint", text: $credentialEndpoint).textInputAutocapitalization(.never).autocorrectionDisabled()
                    SecureField("API key", text: $newCredential).textInputAutocapitalization(.never).autocorrectionDisabled()
                    Button("Review and save") {
                        let value = newCredential
                        newCredential = ""; providerDraft = nil
                        var selected = row; selected.endpoint = credentialEndpoint.isEmpty ? nil : credentialEndpoint
                        submit(.modelCredential(selected, value))
                    }.disabled(newCredential.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || newCredential.utf8.count > 8192)
                    if row.configured && row.canRemove == true {
                        Button("Request key removal in Studio", role: .destructive) {
                            newCredential = ""; providerDraft = nil
                            var selected = row; selected.endpoint = credentialEndpoint.isEmpty ? nil : credentialEndpoint
                            submit(.removeModelCredential(selected))
                        }
                    }
                }
                .navigationTitle(row.label)
                .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Cancel") { providerDraft = nil } } }
            }
        }
    }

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
                note = "Preparing the exact change for review here."
                let review = accessReview
                let approved = try await model.withCompanionAccess(brainID: brainID) {
                    try await $0.reviewedAccessChange(brainID: brainID, change: request) { await review.present($0) }
                }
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

private struct MobileAuthenticationView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    let provider: String
    let revision: String?
    var serverID: String? = nil
    @StateObject private var review = CompanionAccessReview()
    @State private var authentication: MobileCompanionAuthentication?
    @State private var callback = ""
    @State private var working = false
    @State private var note = ""
    private var current: Bool { model.isPaired && model.selectedBrainID == brainID }

    var body: some View {
        Form {
            Text("The installed provider owns sign-in and credentials. This does not enable a model or grant tools.")
            if let auth = authentication {
                Text(verbatim: auth.detail ?? auth.message).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                if let code = auth.userCode { Text(verbatim: "Device code: " + code).textSelection(.enabled) }
                if let address = auth.authUrl ?? auth.verificationUrl, let url = URL(string: address) {
                    Link("Open official provider sign-in", destination: url)
                }
                if auth.pending && auth.callbackRequired == true {
                    Text(provider == "claude-cli" ? "Paste the single code returned by Claude." : "If the final localhost page cannot load on this device, paste its complete callback address.")
                    SecureField(provider == "claude-cli" ? "Claude authorization code" : "Complete callback URL", text: $callback)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                    Button("Complete this sign-in") { control(callback: callback) }.disabled(callback.isEmpty || working || !current)
                }
                Button("Refresh sign-in status") { refresh() }.disabled(working || !current)
                if auth.pending { Button("Cancel this sign-in", role: .destructive) { control(callback: nil) }.disabled(working || !current) }
            }
            if authentication?.pending != true {
                Button("Review starting sign-in") { start() }.disabled(working || !current)
            }
            if working { ProgressView() }
            if !note.isEmpty { Text(verbatim: note) }
        }.navigationTitle(provider + " sign-in")
        .modifier(CompanionAccessReviewSheet(review: review))
        .onChange(of: model.selectedBrainID) { _ in clear() }
        .onChange(of: model.isPaired) { _ in clear() }
        .onDisappear {
            if let auth = authentication, auth.pending, current {
                Task { _ = try? await model.withCompanionAccess(brainID: brainID) {
                    try await $0.controlAuthentication(brainID: brainID, authenticationID: auth.id, callback: nil)
                } }
            }
            clear()
        }
    }
    private func clear() { review.finish(false); authentication = nil; callback = ""; note = "" }
    private func start() {
        guard current, !working else { return }; working = true
        let review = self.review
        Task {
            defer { working = false }
            do {
                let saved = try await model.withCompanionAccess(brainID: brainID) {
                    try await $0.startAuthentication(brainID: brainID, provider: provider, revision: revision, serverID: serverID) { await review.present($0) }
                }
                if current { authentication = saved; note = saved == nil ? "Sign-in request declined." : "Refresh status to see the provider’s progress." }
            } catch { if current { note = error.localizedDescription } }
        }
    }
    private func refresh() {
        guard let auth = authentication, current, !working else { return }; working = true
        Task {
            defer { working = false }
            do { let saved = try await model.withCompanionAccess(brainID: brainID) {
                try await $0.authenticationStatus(brainID: brainID, authenticationID: auth.id)
            }; if current { authentication = saved } } catch { if current { note = error.localizedDescription } }
        }
    }
    private func control(callback: String?) {
        guard let auth = authentication, current, !working else { return }; working = true
        self.callback = ""
        Task {
            defer { working = false }
            do { let saved = try await model.withCompanionAccess(brainID: brainID) {
                try await $0.controlAuthentication(brainID: brainID, authenticationID: auth.id, callback: callback)
            }; if current { authentication = saved } } catch { if current { note = error.localizedDescription } }
        }
    }
}

private struct MobileAdvancedSettingsView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @StateObject private var accessReview = CompanionAccessReview()
    @State private var operations: [MobileAdvancedSettingOperation] = []
    @State private var selection = ""
    @State private var arguments = "{}"
    @State private var result = ""
    @State private var working = false
    @State private var expanded = true
    private var selected: MobileAdvancedSettingOperation? { operations.first { $0.id == selection } }

    var body: some View {
        Form {
            DisclosureGroup("Advanced settings", isExpanded: $expanded) {
                Text("Only registered typed operations are available. Native module configure/revoke and other changes use the same exact source-bound review.")
                Picker("Registered operation", selection: $selection) {
                    ForEach(operations) { row in Text(verbatim: row.label + " · " + row.id).tag(row.id) }
                }
                if let selected {
                    Text(verbatim: "Scope: " + selected.scope + (selected.mutates ? " · Changes settings" : " · Read-only"))
                    DisclosureGroup("Complete input schema") {
                        Text(verbatim: selected.inputSchema).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    }
                    TextEditor(text: $arguments).font(.system(.body, design: .monospaced))
                        .textInputAutocapitalization(.never).autocorrectionDisabled().frame(minHeight: 180)
                        .accessibilityLabel("Operation arguments JSON object")
                    Button(selected.mutates ? "Review exact setting change" : "Inspect") { execute(selected) }
                        .disabled(working || !model.isPaired || model.selectedBrainID != brainID)
                }
            }
            if working { ProgressView() }
            if !result.isEmpty {
                Section("Actual server result") {
                    Text(verbatim: result).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    ShareLink("Copy / export result", item: result)
                }
            }
        }.navigationTitle("Advanced settings")
        .modifier(CompanionAccessReviewSheet(review: accessReview))
        .onChange(of: model.selectedBrainID) { _ in accessReview.finish(false) }
        .task {
            do {
                operations = try await model.withCompanionAccess(brainID: brainID) { try await $0.advancedSettings(brainID: brainID) }
                selection = operations.first?.id ?? ""
            } catch { result = error.localizedDescription }
        }
    }

    private func execute(_ operation: MobileAdvancedSettingOperation) {
        guard !working else { return }
        let arguments = self.arguments, review = accessReview
        working = true
        Task {
            defer { working = false }
            do {
                result = try await model.withCompanionAccess(brainID: brainID) {
                    try await $0.runAdvancedSetting(brainID: brainID, operation: operation, argumentsJSON: arguments) { await review.present($0) }
                }
            } catch { result = error.localizedDescription }
        }
    }
}

private struct MobileMcpRenameView: View {
    @Environment(\.dismiss) private var dismiss
    let brainID: String
    let connection: MobileMcpConnectionNames.Connection
    let request: (String) -> Bool
    let reconnect: () -> Bool
    @State private var name: String
    @State private var stale = false

    init(brainID: String, connection: MobileMcpConnectionNames.Connection, request: @escaping (String) -> Bool, reconnect: @escaping () -> Bool) {
        self.brainID = brainID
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
            if connection.canRequestSignIn == true, let revision = connection.oauthRevision {
                NavigationLink("Sign in with configured MCP provider") {
                    MobileAuthenticationView(brainID: brainID, provider: "mcp-oauth", revision: revision, serverID: connection.id)
                }
            }
            Text("Review the old and new names here. Use plain text without paths, URLs, or credentials.")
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
            Button("Review and save") { if request(draft) { dismiss() } else { stale = true } }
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
            Button("Review and save") {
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
            Button("Review here", role: review.disabling ? .destructive : nil) {
                if !working { submit(review.change) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { review in
            Text(verbatim: review.preview + "\n\nReview the full server detail here before approving.")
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
    @State private var cli: String
    @State private var resident: String
    @State private var includeTask: Bool
    @State private var includeActivity: Bool
    @State private var maxCharacters: String

    init(settings: MobileModelConnections, row: MobileModelConnections.Channel, save: @escaping (MobileAccessChange) -> Void) {
        self.settings = settings; self.row = row; self.save = save
        _provider = State(initialValue: row.provider); _endpoint = State(initialValue: row.endpoint ?? "")
        _model = State(initialValue: row.model); _output = State(initialValue: String(row.maxOutputTokens))
        _enabled = State(initialValue: row.enabled)
        _cli = State(initialValue: row.cliExecutable ?? "")
        _resident = State(initialValue: row.localResidentBytes.map(String.init) ?? "")
        _includeTask = State(initialValue: row.context?.includeTask ?? true)
        _includeActivity = State(initialValue: row.context?.includeActivity ?? false)
        _maxCharacters = State(initialValue: row.context?.maxCharacters.description ?? "")
    }

    private var custom: Bool { ["loopback", "public-https"].contains(settings.providers.first { $0.provider == provider }?.endpointMode ?? "") }
    private var cleanEndpoint: String { endpoint.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var cleanModel: String { model.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var moved: Bool { provider != row.provider || custom && cleanEndpoint != row.endpoint }
    private var ready: Bool {
        guard settings.providers.contains(where: { $0.provider == provider }), let count = Int(output),
              (1...65536).contains(count), resident.isEmpty || (Int(resident).map { $0 >= 0 } ?? false),
              maxCharacters.isEmpty || (Int(maxCharacters).map { $0 > 0 } ?? false) else { return false }
        return (!custom || ((cleanEndpoint.hasPrefix("https://") || cleanEndpoint.hasPrefix("http://")) && cleanEndpoint.utf8.count <= 2048)) &&
            (moved || !enabled || !cleanModel.isEmpty)
    }

    var body: some View {
        Form {
            Text("Optional helper, not Omni’s brain. Review local/private URLs, model paths, CLI and memory reservations here. New providers and URLs start disabled.")
            Picker("Provider", selection: $provider) {
                ForEach(settings.providers) { item in Text(verbatim: item.label).tag(item.provider) }
            }
            if custom {
                TextField("API base URL", text: $endpoint).keyboardType(.URL)
                    .textInputAutocapitalization(.never).autocorrectionDisabled()
            }
            TextField("Model ID", text: $model).textInputAutocapitalization(.never).autocorrectionDisabled()
            TextField("Maximum output tokens", text: $output).keyboardType(.numberPad)
            TextField("CLI executable (optional)", text: $cli).textInputAutocapitalization(.never).autocorrectionDisabled()
            TextField("Local resident bytes (optional)", text: $resident).keyboardType(.numberPad)
            Toggle("Include task context", isOn: $includeTask)
            Toggle("Include activity context", isOn: $includeActivity)
            TextField("Context maximum characters (optional)", text: $maxCharacters).keyboardType(.numberPad)
            Toggle("Enabled", isOn: Binding(get: { !moved && enabled }, set: { enabled = $0 })).disabled(moved)
            Button("Review and save") {
                guard ready, let count = Int(output) else { return }
                save(.modelConnection(channel: row.channel, revision: settings.revision, provider: provider,
                    endpoint: custom ? cleanEndpoint : nil, model: cleanModel, enabled: !moved && enabled, maxOutputTokens: count,
                    cliExecutable: cli.isEmpty ? nil : cli, localResidentBytes: Int(resident),
                    context: Int(maxCharacters).map { .init(includeTask: includeTask, includeActivity: includeActivity, maxCharacters: $0) }))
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
    @StateObject private var accessReview = CompanionAccessReview()
    @State private var exportedSource: String?

    var body: some View {
        List {
            if let note { Text(verbatim: note).foregroundStyle(.secondary) }
            if working { ProgressView() }
            Button("Refresh") { submit(nil) }.disabled(working)
            if let detail {
                Section("Installation") {
                    Text(verbatim: detail.plugin.version + " · " + detail.plugin.contentSha256).font(.caption)
                    Button("Load complete installed source") {
                        Task {
                            do { exportedSource = try await model.withCompanionAccess(brainID: brainID) {
                                try await $0.pluginSource(brainID: brainID, pluginID: pluginID, contentSha256: detail.plugin.contentSha256)
                            } } catch { note = error.localizedDescription }
                        }
                    }
                    if let exportedSource {
                        ShareLink("Export package", item: exportedSource)
                        NavigationLink("Edit installed source as new version") {
                            MobilePluginDraftView(brainID: brainID, template: exportedSource, target: detail.plugin)
                        }
                        Text(verbatim: exportedSource).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    }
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
                        Text("This package cannot pass the current activation safety gate.")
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
                        Text(detail.canEnableGlobally ? "Enable the installed version before granting access." : "This package cannot pass the current activation safety gate.")
                        if detail.instanceEnabled {
                            Button("Request disable for this brain") { submit(.instance(detail, enabled: false, capabilities: caps, tools: levels)) }
                        }
                    }
                }.disabled(working)
            }
        }
        .navigationTitle(detail?.plugin.label ?? "Plugin access")
        .modifier(CompanionAccessReviewSheet(review: accessReview))
        .onChange(of: model.selectedBrainID) { _ in accessReview.finish(false) }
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
                note = "Preparing the exact change for review here."
                let review = accessReview
                let approved = try await model.withCompanionAccess(brainID: brainID) {
                    try await $0.reviewedAccessChange(brainID: brainID, change: request) { await review.present($0) }
                }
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
    @StateObject private var accessReview = CompanionAccessReview()

    init(brainID: String, template: String, target: MobileAccessPlugin? = nil) {
        self.brainID = brainID; self.target = target; _source = State(initialValue: template)
    }

    var body: some View {
        Form {
            Section("Plugin package JSON") {
                Text(target == nil ? "Edit the starter or paste a complete package." :
                    "Enter a new version and the complete source.")
                    .font(.footnote)
                TextEditor(text: $source).font(.system(.body, design: .monospaced))
                    .textInputAutocapitalization(.never).autocorrectionDisabled()
                    .frame(minHeight: 260).accessibilityLabel("Plugin package JSON").disabled(working || saved)
                Text("Paste complete package JSON including native backend/application/training source. Every server review page must be approved here. Saving does not activate code.")
                    .font(.footnote)
            }
            if let note { Text(verbatim: note).foregroundStyle(.secondary) }
            Button("Review and save") {
                request = source; sendID = UUID()
            }.disabled(working || saved || source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .navigationTitle(target == nil ? "Draft a plugin" : "Draft a new version")
        .modifier(CompanionAccessReviewSheet(review: accessReview))
        .onChange(of: model.selectedBrainID) { _ in accessReview.finish(false) }
        .task(id: sendID) { await submit() }
    }

    private func submit() async {
        guard let source = request else { return }
        request = nil; working = true
        defer { working = false }
        note = "Review every complete source page here. Saving does not activate code."
        let brainID = self.brainID
        let change = MobileAccessChange.pluginDraft(source: source, target: target)
        do {
            let review = accessReview
            saved = try await model.withCompanionAccess(brainID: brainID) {
                try await $0.reviewedAccessChange(brainID: brainID, change: change) { await review.present($0) }
            }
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
