import SwiftUI

struct MobileAccessControlsView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @State private var snapshot: MobileAccessSnapshot?
    @State private var levels: [String: MobileAccessLevel] = [:]
    @State private var request: MobileAccessChange?
    @State private var loadID = UUID()
    @State private var working = false
    @State private var note: String?

    var body: some View {
        List {
            Section {
                Text("Approve each change in the Studio window. Plugin installation, authoring and trusted native modules are managed in Studio.")
                    .font(.footnote)
                if let note { Text(verbatim: note).foregroundStyle(.secondary) }
                if working { ProgressView() }
                Button("Refresh") { submit(nil) }.disabled(working)
            }
            if let snapshot {
                Section("Installed plugins") {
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
            let saved = try await model.withCompanionAccess(brainID: brainID) { try await $0.inspectAccess(brainID: brainID) }
            snapshot = saved
            levels.removeAll()
        } catch {
            if !Task.isCancelled { note = error.localizedDescription; snapshot = nil }
        }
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
