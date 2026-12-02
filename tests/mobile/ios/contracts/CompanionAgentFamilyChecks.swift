// Run without building the app:
// awk '1' mobile/ios/OmniCompanion/Models.swift tests/mobile/ios/contracts/CompanionAgentFamilyChecks.swift | swift -
import Foundation

let policyRevision = String(repeating: "a", count: 64)
let configSha256 = String(repeating: "b", count: 64)

func agentFamilyFixture(canConfigure: Bool? = nil, enabled: Bool = true) throws -> MobileAgentFamilyPolicy {
    var family: [String: Any] = ["policyRevision": policyRevision, "configSha256": configSha256,
        "enabled": enabled, "maximum": 3, "branchOverrideEnabled": false]
    if let canConfigure { family["canConfigure"] = canConfigure }
    let snapshot: [String: Any] = ["schemaVersion": 1, "brainId": "brain", "policyRevision": 1,
        "permissions": [], "plugins": [], "agentFamily": family]
    return try JSONDecoder().decode(MobileAccessSnapshot.self, from: JSONSerialization.data(withJSONObject: snapshot)).agentFamily!
}

let legacy = try agentFamilyFixture()
precondition(legacy.configure(enabled: true, maximum: 4, branchOverrideEnabled: true) == nil)
precondition(legacy.change()?.body["action"] as? String == "disable")
precondition(legacy.change(loweringTo: 2)?.body["action"] as? String == "lower-limit")

let unsupported = try agentFamilyFixture(canConfigure: false)
precondition(unsupported.configure(enabled: false, maximum: 3, branchOverrideEnabled: false) == nil)

let reviewed = try agentFamilyFixture(canConfigure: true, enabled: false)
let change = reviewed.configure(enabled: true, maximum: 9_007_199_254_740_991, branchOverrideEnabled: true)!
let expected: NSDictionary = ["kind": "agent-family-policy", "action": "configure", "confirmed": true,
    "policyRevision": policyRevision, "configSha256": configSha256, "enabled": true,
    "maximum": 9_007_199_254_740_991, "branchOverrideEnabled": true]
precondition(NSDictionary(dictionary: change.body).isEqual(expected))
precondition(reviewed.configure(enabled: false, maximum: 1, branchOverrideEnabled: false)?.body["maximum"] as? Int == 1)
precondition(reviewed.configure(enabled: true, maximum: 0, branchOverrideEnabled: false) == nil)
precondition(reviewed.configure(enabled: true, maximum: 9_007_199_254_740_992, branchOverrideEnabled: false) == nil)
precondition(reviewed.configure(enabled: false, maximum: 3, branchOverrideEnabled: false) == nil)
print("PASS exact agent family configuration, limits, and legacy fallback")
