package ai.omniagi.companion

import org.junit.Assert.assertEquals
import org.junit.Test

class BrainMapViewportStateTest {
    @Test fun zoomIsClampedToTheFullGraphRange() {
        val viewport = BrainMapViewportState(20)
        assertEquals(40, viewport.zoomPercent)
        viewport.zoomTo(650)
        assertEquals(650, viewport.zoomPercent)
        viewport.zoomTo(1000)
        assertEquals(800, viewport.zoomPercent)
    }

    @Test fun resetReturnsZoomAndBothPanAxesToTheOrigin() {
        val viewport = BrainMapViewportState(800)
        viewport.panTo(410, 380, 1200, 1000, 240, 200)
        viewport.reset()
        assertEquals(100, viewport.zoomPercent)
        assertEquals(0, viewport.x)
        assertEquals(0, viewport.y)
    }

    @Test fun liveReplacementRetainsPanWhereItStillFitsAndClampsSmallerBounds() {
        val viewport = BrainMapViewportState(450)
        viewport.panTo(410, 380, 1000, 900, 240, 200)
        viewport.reframe(850, 600, 240, 200)
        assertEquals(410, viewport.x)
        assertEquals(380, viewport.y)
        viewport.reframe(630, 125, 240, 200)
        assertEquals(390, viewport.x)
        assertEquals(0, viewport.y)
        assertEquals(450, viewport.zoomPercent)
    }
}
