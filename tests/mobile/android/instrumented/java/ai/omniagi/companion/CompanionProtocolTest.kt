package ai.omniagi.companion

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/** Uses Android's real JSON implementation; no gateway, brain, or model is started. */
@RunWith(AndroidJUnit4::class)
class CompanionProtocolTest {
    private fun stream(sequence: Number = 0, brain: String = "brain", turn: String = "turn") = JSONObject()
        .put("type", "stream").put("event", JSONObject().put("brainId", brain).put("turnId", turn)
            .put("sequence", sequence).put("type", "future-compatible-event"))

    private fun result(turn: String = "turn") = JSONObject().put("type", "result").put("turnId", turn)
        .put("brainMessage", JSONObject().put("content", ""))

    private fun rejects(block: () -> Unit) {
        try { block() } catch (_: Exception) { return }
        fail("Expected the invalid protocol receipt to be rejected")
    }

    private fun agentFamily(canConfigure: Boolean? = null, enabled: Boolean = true): MobileAgentFamilyPolicy {
        val family = JSONObject().put("policyRevision", "a".repeat(64)).put("configSha256", "b".repeat(64))
            .put("enabled", enabled).put("maximum", 3).put("branchOverrideEnabled", false)
        if (canConfigure != null) family.put("canConfigure", canConfigure)
        val snapshot = JSONObject("""{"schemaVersion":1,"brainId":"brain","policyRevision":1,"permissions":[],"plugins":[]}""")
            .put("agentFamily", family)
        return requireNotNull(MobileAccessSnapshot.parse("brain", snapshot).agentFamily)
    }

    @Test fun agentFamilyConfigurationRequiresAnOptInWithoutRemovingLegacyActions() {
        val legacy = agentFamily()
        assertNull(legacy.configure(enabled = true, maximum = 4, branchOverrideEnabled = true))
        assertEquals("disable", legacy.change().getString("action"))
        assertEquals("lower-limit", legacy.change(loweringTo = 2).getString("action"))
        assertNull(agentFamily(canConfigure = false).configure(enabled = false, maximum = 3, branchOverrideEnabled = false))
    }

    @Test fun agentFamilyConfigurationSendsTheExactReviewedSelectionAndSafeIntegerLimit() {
        val policy = agentFamily(canConfigure = true, enabled = false)
        val body = requireNotNull(policy.configure(enabled = true, maximum = 9_007_199_254_740_991L, branchOverrideEnabled = true))
        assertEquals(setOf("kind", "action", "confirmed", "policyRevision", "configSha256", "enabled", "maximum", "branchOverrideEnabled"),
            body.keys().asSequence().toSet())
        assertEquals("agent-family-policy", body.get("kind"))
        assertEquals("configure", body.get("action"))
        assertEquals(true, body.get("confirmed"))
        assertEquals("a".repeat(64), body.get("policyRevision"))
        assertEquals("b".repeat(64), body.get("configSha256"))
        assertEquals(true, body.get("enabled"))
        assertEquals(9_007_199_254_740_991L, body.get("maximum"))
        assertEquals(true, body.get("branchOverrideEnabled"))
        assertEquals(1L, policy.configure(enabled = false, maximum = 1, branchOverrideEnabled = false)?.get("maximum"))
        assertNull(policy.configure(enabled = true, maximum = 0, branchOverrideEnabled = false))
        assertNull(policy.configure(enabled = true, maximum = 9_007_199_254_740_992L, branchOverrideEnabled = false))
        assertNull(policy.configure(enabled = false, maximum = 3, branchOverrideEnabled = false))
    }

    @Test fun requiresProtocolTwoAndValidPairCredentials() {
        val response = JSONObject().put("schemaVersion", 1).put("protocolVersion", 2)
            .put("token", "A".repeat(43)).put("device", JSONObject().put("id", "device-1"))
        OmniGatewayClient.validatePairingResponse(response)
        rejects { OmniGatewayClient.validatePairingResponse(JSONObject(response.toString()).put("protocolVersion", 1)) }
        rejects { OmniGatewayClient.validatePairingResponse(JSONObject(response.toString()).put("token", "")) }
    }

    @Test fun exactTurnFenceRejectsForeignStreamAndTerminal() {
        rejects { CompanionStreamGuard("brain", "turn").accept(stream(brain = "other")) }
        rejects { CompanionStreamGuard("brain", "turn").accept(stream(turn = "other")) }
        rejects { CompanionStreamGuard("brain", "turn").accept(result("other")) }
        rejects { CompanionStreamGuard("brain", "turn").accept(JSONObject().put("type", "result").put("turnId", "turn")) }
    }

    @Test fun ignoresDuplicateSequenceAndAllowsUnknownFutureEventKinds() {
        val guard = CompanionStreamGuard("brain", "turn")
        assertTrue(guard.accept(stream(2)))
        assertFalse(guard.accept(stream(2)))
        assertFalse(guard.accept(stream(1)))
        assertNull(OmniGatewayClient.parseChatFrame(stream(3)))
        assertTrue(guard.accept(result()))
        guard.finish()
    }

    @Test fun eofAndAnyNonblankPostTerminalDataAreNotSuccess() {
        rejects { CompanionStreamGuard("brain", "turn").finish() }
        val guard = CompanionStreamGuard("brain", "turn")
        guard.accept(result())
        rejects { guard.accept(stream(1)) }
        rejects { guard.accept(result()) }
        rejects { guard.accept(JSONObject().put("type", "future-envelope")) }
    }

    @Test fun rejectsNegativeFractionalAndUnsafeSequences() {
        for (sequence in listOf<Number>(-1, 0.5, 9_007_199_254_740_992L))
            rejects { CompanionStreamGuard("brain", "turn").accept(stream(sequence)) }
    }

    @Test fun parsesCommittedReplyAndSavingPhaseWithoutInventingPublicTokens() {
        val reply = OmniGatewayClient.parseChatFrame(JSONObject().put("type", "stream").put("event", JSONObject()
            .put("type", "chat-reply-committed").put("brainMessage", JSONObject().put("content", "Saved reply"))
            .put("pendingActions", 2))) as ChatFrame.ReplyCommitted
        assertEquals("Saved reply", reply.content)
        assertEquals(2, reply.pendingActions)
        val phase = OmniGatewayClient.parseChatFrame(JSONObject().put("type", "stream").put("event", JSONObject()
            .put("type", "chat-phase").put("phase", "action-result-learning"))) as ChatFrame.Phase
        assertTrue(phase.label.contains("action results"))
    }

    @Test fun uploadReceiptNeverClaimsWeightsChangedFromTransportSuccess() {
        val incomplete = JSONObject("""{"schemaVersion":1,"results":[{"sourceId":"source"}]}""")
        assertTrue(OmniGatewayClient.experienceReceipt(incomplete, "test.skill").summary.contains("Review coverage"))
        val rejected = JSONObject("""{"schemaVersion":1,"results":[{"warnings":["skipped"],"coverage":{"complete":false,"rejectedFiles":1}}]}""")
        val receipt = OmniGatewayClient.experienceReceipt(rejected, "test.skill")
        assertEquals(1, receipt.warningCount)
        assertFalse(receipt.summary.contains("complete source coverage"))
    }

    @Test fun acceleratorUpdateUsesOnlyAnObservedDeviceAndExactReviewedConfiguration() {
        val hash = "b".repeat(64)
        val review = OmniGatewayClient.validatedAcceleratorSettings(JSONObject("""
            {"schemaVersion":1,"configSha256":"$hash","allowAutomaticIncrease":true,"devices":[
              {"id":"gpu:inert","label":"Inert GPU","kind":"gpu","backend":"mps","totalBytes":8192,
                "availableBytes":null,"unifiedMemory":true,"allocation":{"deviceId":"gpu:inert","enabled":true,
                  "mode":"auto","percent":90,"autoIncrease":false}}]}
        """.trimIndent()))
        val original = review.devices.single().allocation
        val body = OmniGatewayClient.confirmedAcceleratorUpdate(review,
            original.copy(mode = "manual", percent = 42.0, autoIncrease = true))
        assertEquals(hash, body.getString("configSha256"))
        assertTrue(body.getBoolean("confirmed"))
        assertEquals(3, body.length())
        val allocation = body.getJSONObject("allocation")
        assertEquals("gpu:inert", allocation.getString("deviceId"))
        assertEquals("manual", allocation.getString("mode"))
        assertEquals(42, allocation.getInt("percent"))
        assertTrue(allocation.getBoolean("autoIncrease"))
        rejects { OmniGatewayClient.confirmedAcceleratorUpdate(review, original.copy(deviceId = "gpu:unreviewed")) }
        rejects { OmniGatewayClient.confirmedAcceleratorUpdate(review, original.copy(percent = 101.0)) }
        val fixedCap = review.copy(allowAutomaticIncrease = false)
        rejects { OmniGatewayClient.confirmedAcceleratorUpdate(fixedCap, original.copy(autoIncrease = true)) }
        assertFalse(OmniGatewayClient.confirmedAcceleratorUpdate(fixedCap, original)
            .getJSONObject("allocation").getBoolean("autoIncrease"))
    }

    @Test fun brainSettingChangeRequiresReviewedOwnerAndAutoLoadRevision() {
        val hash = "d".repeat(64)
        val value = JSONObject("""
            {"schemaVersion":1,"brainId":"brain","configSha256":"$hash","onlineLearning":true,
             "activeMode":false,"bestWorkEnabled":false,"bestWorkExplorationBranches":16,"autoLoad":false,"autoLoadRevision":4}
        """.trimIndent())
        val saved = OmniGatewayClient.validatedBrainSettings("brain", value)
        val body = OmniGatewayClient.confirmedBrainSettingChange("brain", saved, MobileBrainSettingChange.Toggle(MobileBrainToggle.AUTO_LOAD, true))
        assertEquals(6, body.length())
        assertEquals("brain", body.getString("brainId"))
        assertEquals(hash, body.getString("configSha256"))
        assertEquals(4L, body.getLong("autoLoadRevision"))
        assertEquals("autoLoad", body.getString("setting"))
        assertTrue(body.getBoolean("value"))
        assertTrue(body.getBoolean("confirmed"))
        rejects { OmniGatewayClient.validatedBrainSettings("other", value) }
        rejects { OmniGatewayClient.validatedBrainSettings("brain", JSONObject(value.toString()).put("onlineLearning", "true")) }
        rejects { OmniGatewayClient.confirmedBrainSettingChange("brain", saved, MobileBrainSettingChange.Candidates(17)) }
    }

    @Test fun generatedMediaRequiresExactOwnerCursorAndSignature() {
        val value = JSONObject("""
            {"schemaVersion":1,"brainId":"brain","nextCursor":"exact-cursor","artifacts":[
              {"id":"native-picture","modality":"image","mimeType":"image/png","bytes":128,
               "createdAt":"2026-11-27T00:00:00Z","available":true,"playbackId":"local-lease"}]}
        """.trimIndent())
        val reviewed = OmniGatewayClient.validatedGeneratedMedia("brain", null, value)
        assertEquals("exact-cursor", reviewed.nextCursor)
        assertTrue(reviewed.artifacts.single().canDownload)
        rejects { OmniGatewayClient.validatedGeneratedMedia("other", null, value) }
        rejects { OmniGatewayClient.validatedGeneratedMedia("brain", "exact-cursor", value) }
        assertTrue(MobileGeneratedArtifact.matchesType(byteArrayOf(137.toByte(), 80, 78, 71, 13, 10, 26, 10), "image/png"))
        assertFalse(MobileGeneratedArtifact.matchesType("<svg/>".toByteArray(), "image/png"))
    }

    @Test fun nativeControlRetainsAnExactTargetWithoutExposingMergeStop() {
        val value = JSONObject("""
            {"schemaVersion":1,"brainId":"brain","canMessage":true,"helpers":[],
             "native":[{"id":"fork","name":"Native fixture","state":"idle"}],
             "jobs":[{"id":"job","childId":"fork","kind":"merge","state":"queued","updatedAt":"2026-11-27T00:00:00Z","canStop":false}]}
        """.trimIndent())
        val saved = OmniGatewayClient.validatedAgentStatus(value, "brain")
        assertEquals("fork", saved.native.single().id)
        assertFalse(saved.jobs.single().canStop)
        rejects { OmniGatewayClient.validatedAgentStatus(value, "other-brain") }
        val bad = JSONObject(value.toString())
        bad.getJSONArray("jobs").getJSONObject(0).put("state", "applying").put("canStop", true)
        rejects { OmniGatewayClient.validatedAgentStatus(bad, "brain") }
        val body = OmniGatewayClient.confirmedAgentRequest(MobileAgentIntent.Message("fork", "actual-request", "Hello"))
        assertEquals("message-native", body.getString("command"))
        assertEquals("fork", body.getString("childId"))
        assertEquals("actual-request", body.getString("requestId"))
        assertTrue(body.getBoolean("confirmed"))
        assertEquals(5, body.length())
        rejects { OmniGatewayClient.confirmedAgentRequest(MobileAgentIntent.Message("fork", "id", "é".repeat(2049))) }
        val create = OmniGatewayClient.confirmedAgentRequest(MobileAgentIntent.CreateFork("review", "Reviewed fork"))
        assertEquals("create-native-fork", create.getString("command"))
        assertEquals("review", create.getString("reviewId"))
        assertEquals("Reviewed fork", create.getString("name"))
        assertTrue(create.getBoolean("confirmed"))
        assertEquals(4, create.length())
        rejects { OmniGatewayClient.confirmedAgentRequest(MobileAgentIntent.CreateFork("review", "unsafe\nname")) }
        val confirm = OmniGatewayClient.confirmedAgentRequest(MobileAgentIntent.ConfirmMerge("merge-review", "fork"))
        assertEquals("confirm-native-merge", confirm.getString("command"))
        assertEquals("merge-review", confirm.getString("reviewId"))
        assertEquals("fork", confirm.getString("childId"))
        assertTrue(confirm.getBoolean("confirmed"))
        assertEquals(4, confirm.length())
    }
}
