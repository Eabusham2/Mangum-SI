package ai.omniagi.companion

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class MobileGoogleWorkspaceAccessTest {
    private val revision = "a1".repeat(32)

    private fun snapshot(capability: JSONObject? = null) =
        JSONObject("""{"schemaVersion":1,"brainId":"brain-a","policyRevision":1,"permissions":[],"plugins":[]}""")
            .put("googleWorkspaceSignIn", capability)

    @Test fun signInRequiresAValidAdvertisedLowercaseRevision() {
        val legacy = MobileAccessSnapshot.parse("brain-a", snapshot())
        assertNull(legacy.googleWorkspaceSignInRequest())
        for (value in listOf(null, revision.uppercase(), revision.dropLast(1), "g".repeat(64), 5)) {
            val saved = MobileAccessSnapshot.parse("brain-a", snapshot(JSONObject().put("revision", value)))
            assertNull(saved.googleWorkspaceSignInRequest())
        }
    }

    @Test fun requestIsBoundToTheExpectedBrainAndContainsOnlyConfirmedIntent() {
        val reply = snapshot(JSONObject().put("revision", revision).put("unexpected", "do not forward"))
        assertThrows(IllegalArgumentException::class.java) { MobileAccessSnapshot.parse("brain-b", reply) }
        val saved = MobileAccessSnapshot.parse("brain-a", reply)
        val body = requireNotNull(saved.googleWorkspaceSignInRequest())
        assertEquals(setOf("kind", "revision", "confirmed"), body.keys().asSequence().toSet())
        assertEquals("google-workspace-sign-in", body.get("kind"))
        assertEquals(revision, body.get("revision"))
        assertEquals(true, body.get("confirmed"))
    }
}
