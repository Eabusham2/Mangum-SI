package ai.omniagi.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class CompanionNavigationTest {
    @Test fun keyboardDismissalAlwaysPrecedesScreenNavigation() {
        CompanionScreen.entries.forEach { screen ->
            assertEquals(CompanionBackTarget.HIDE_KEYBOARD, companionBackTarget(screen, true))
        }
    }
    @Test fun chatBackReturnsToConnectionRatherThanTerminatingWork() {
        assertEquals(CompanionBackTarget.CONNECTION, companionBackTarget(CompanionScreen.CHAT, false))
    }
    @Test fun onlyRootDestinationsBackgroundTheCompanion() {
        assertEquals(CompanionBackTarget.BACKGROUND, companionBackTarget(CompanionScreen.CONNECTION, false))
        assertEquals(CompanionBackTarget.BACKGROUND, companionBackTarget(CompanionScreen.PAIRING, false))
    }

    @Test fun savedControlModulesOpenTheControlsViewByModuleIdOrRecordId() {
        val record = MobileBrainMapRecord("inspection-a", "control-module", "Control module", "Saved controls", "controls-a")
        assertEquals(MobileBrainMapRowTarget("controls", "controls-a"), record.storedRowTarget)
        assertEquals(MobileBrainMapRowTarget("controls", "inspection-a"), record.copy(moduleId = null).storedRowTarget)
        assertEquals(MobileBrainMapRowTarget("connections", "controls-a"), record.copy(kind = "module").storedRowTarget)
    }

    @Test fun rowNavigationKeepsTheControlViewWithoutMakingEvidenceAnAction() {
        val control = MobileBrainMapRecord("slot-a", "control", "Retain gain", "Stored value 0.25")
        val page = MobileBrainMapPage("region-a", true, "", listOf(control), "more-controls",
            view = "controls", moduleId = "controls-a", row = 1, moduleRows = 3)
        assertEquals("controls", page.storedRowView)
        assertEquals("connections", page.copy(view = "connections").storedRowView)
        assertEquals("connections", page.copy(view = null).storedRowView)
        assertNull(control.storedRowTarget)
    }
}
