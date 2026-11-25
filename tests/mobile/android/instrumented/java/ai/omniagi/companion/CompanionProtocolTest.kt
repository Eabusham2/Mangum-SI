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
}
