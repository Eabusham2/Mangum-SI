package ai.omniagi.companion

import java.nio.ByteBuffer
import java.util.Base64
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LiveScreenProjectionTest {
    @Test
    fun usesTheSeparateWorkingObservationScreenSource() {
        val screen = LiveObservationSource.valueOf("SCREEN")
        assertEquals("screen", screen.wire)
        assertEquals("image/png", screen.mimeType)
    }

    @Test
    fun consumesAnOsGrantOnlyOnceAfterTheSameChatReturnsToTheForeground() {
        val consent = LiveScreenConsent<String, String>()
        assertTrue(consent.request("chat-a"))
        assertFalse(consent.request("chat-b"))
        assertEquals("chat-a", consent.resolve("os-grant", 10_000))
        assertNull(consent.take("chat-a", foreground = false, now = 10_010))
        assertEquals("os-grant", consent.take("chat-a", foreground = true, now = 10_020))
        assertNull(consent.take("chat-a", foreground = true, now = 10_030))
        assertFalse(consent.pending)
    }

    @Test
    fun cancellationKeepsLatePickerResultsFromStartingOrReauthorizingCapture() {
        val consent = LiveScreenConsent<String, String>()
        consent.request("chat-a")
        consent.cancel()
        assertFalse(consent.request("chat-b"))
        assertNull(consent.resolve("stale-os-grant", 10_000))
        assertNull(consent.take("chat-b", foreground = true, now = 10_001))
        assertTrue(consent.request("chat-b"))
        assertEquals("chat-b", consent.resolve(null, 10_010))
        assertNull(consent.take("chat-b", foreground = true, now = 10_011))
    }

    @Test
    fun discardsExpiredGrantsAndGrantsThatReturnToADifferentChat() {
        val consent = LiveScreenConsent<String, String>()
        consent.request("chat-a")
        consent.resolve("old-grant", 10_000)
        assertNull(consent.take("chat-a", foreground = true, now = 20_000))
        consent.request("chat-a")
        consent.resolve("wrong-chat", 20_010)
        assertNull(consent.take("chat-b", foreground = true, now = 20_020))
        assertNull(consent.take("chat-a", foreground = true, now = 20_021))
        consent.request("chat-a")
        consent.resolve("lost-foreground", 20_030)
        consent.discardApproved()
        assertNull(consent.take("chat-a", foreground = true, now = 20_040))
    }

    @Test
    fun virtualDisplayGeometryStaysBoundedAndTracksTheSourceAspect() {
        assertEquals(LiveScreenSize(144, 320), boundedLiveScreenSize(1080, 2400))
        assertEquals(LiveScreenSize(320, 144), boundedLiveScreenSize(2400, 1080))
        assertEquals(LiveScreenSize(320, 320), boundedLiveScreenSize(2000, 2000))
        assertEquals(LiveScreenSize(40, 20), boundedLiveScreenSize(40, 20))
    }

    @Test
    fun fitsThePortraitCropToTheExactLeaseWithoutReadingStridePadding() {
        val input = ByteBuffer.allocate(25).apply {
            position(1)
            put(5, 0xff.toByte()) // red at (1, 0), after the one-byte buffer offset
            put(19, 0xff.toByte()) // blue at (1, 1), after four bytes of row padding
        }
        val black = 0xff000000.toInt()
        assertArrayEquals(
            intArrayOf(black, 0xffff0000.toInt(), black, black, 0xff0000ff.toInt(), black),
            liveScreenPixels(input, 12, 4, 1, 0, 1, 2, 3, 2),
        )
        input.limit(19)
        assertNull(liveScreenPixels(input, 12, 4, 1, 0, 1, 2, 3, 2))
    }

    @Test
    fun dropsAnOversizePngRatherThanSendingATruncatedFrame() {
        val png = Base64.getDecoder().decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a5bQAAAAASUVORK5CYII=",
        )
        assertArrayEquals(png, liveScreenPngPacket(png.size) { it.write(png); true })
        assertNull(liveScreenPngPacket(png.size - 1) {
            it.write(png, 0, png.size - 1)
            it.write(png.last().toInt())
            true
        })
        assertNull(liveScreenPngPacket(png.size) { it.write(png); false })
    }
}
