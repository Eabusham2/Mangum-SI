package ai.omniagi.companion

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LiveObservationPacketsTest {
    @Test
    fun microphoneUsesBoundedLittleEndianNormalizedFloatPcm() {
        val samples = shortArrayOf(Short.MIN_VALUE, 16_384, 0, Short.MAX_VALUE)
        assertArrayEquals(
            byteArrayOf(0, 0, -128, -65, 0, 0, 0, 63),
            liveMicrophonePacket(samples, samples.size, 8),
        )
    }

    @Test
    fun aBusyOrStoppedSensorCannotClaimAnotherUpload() {
        val sink = LiveFrameGate()
        assertTrue(sink.claim())
        assertFalse(sink.claim())
        sink.release()
        assertTrue(sink.claim())
        sink.close()
        sink.release()
        assertFalse(sink.claim())
    }

    @Test
    fun cameraHonorsRotatedGeometryWithColorInTheNegotiatedFrame() {
        val y = LiveSamplePlane { x, row -> if (x == 0 && row == 0) 81 else 16 }
        val u = LiveSamplePlane { _, _ -> 90 }
        val v = LiveSamplePlane { _, _ -> 240 }
        assertArrayEquals(
            intArrayOf(0xffb30000.toInt(), 0xffff0000.toInt(), 0xffb30000.toInt(), 0xffb30000.toInt()),
            liveCameraPixels(0, 0, 2, 2, 90, 2, 2, y, u, v),
        )
    }
}
