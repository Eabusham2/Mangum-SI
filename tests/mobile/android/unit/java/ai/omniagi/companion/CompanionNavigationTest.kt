package ai.omniagi.companion

import org.junit.Assert.assertEquals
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
}
