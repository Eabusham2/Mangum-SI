package ai.omniagi.companion

import java.io.IOException
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class CapturedTaskMediaTest {
    @get:Rule
    val cache = TemporaryFolder()

    @Test
    fun transmitsOriginalCameraAndMicrophoneFilesWithTheirMediaTypes() {
        val photo = byteArrayOf(-1, -40, 8, 0, -1, -39)
        val audio = byteArrayOf(0, 0, 0, 24, 102, 116, 121, 112, -1)
        for ((kind, expectedType, bytes) in listOf(
            Triple(CapturedTaskMediaKind.PHOTO, "image/jpeg", photo),
            Triple(CapturedTaskMediaKind.MICROPHONE, "audio/mp4", audio),
        )) {
            val path = cache.newFile().apply { writeBytes(bytes) }
            val result = CapturedTaskMedia(path, kind).transmit { _, mimeType, length, source ->
                assertEquals(expectedType, mimeType)
                assertEquals(bytes.size.toLong(), length)
                assertArrayEquals(bytes, source.readBytes())
                "task-receipt"
            }
            assertEquals("task-receipt", result)
            assertFalse(path.exists())
        }
    }

    @Test
    fun emptyRecordingIsNeverSentAndDoesNotLeavePrivateStaging() {
        val path = cache.newFile()
        assertThrows(IOException::class.java) {
            CapturedTaskMedia(path, CapturedTaskMediaKind.MICROPHONE).transmit { _, _, _, _ ->
                throw AssertionError("Empty captured media reached attachment transport")
            }
        }
        assertFalse(path.exists())
    }

    @Test
    fun failedTransportAlsoDiscardsThePrivateCapture() {
        val path = cache.newFile().apply { writeBytes(byteArrayOf(1)) }
        assertThrows(IOException::class.java) {
            CapturedTaskMedia(path, CapturedTaskMediaKind.PHOTO).transmit { _, _, _, _ ->
                throw IOException("Studio could not be reached")
            }
        }
        assertFalse(path.exists())
    }
}
