import SwiftUI

@main
struct OmniCompanionApp: App {
    @StateObject private var model = CompanionViewModel()

    init() {
        // A new process can't continue an earlier app's approved handoff.
        // A still-running ReplayKit extension sees that permit disappear.
        SystemScreenBroadcastStore.configured()?.revoke()
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
        }
    }
}
