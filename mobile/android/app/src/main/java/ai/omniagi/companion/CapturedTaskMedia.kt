package ai.omniagi.companion

import java.io.File
import java.io.IOException
import java.io.InputStream

internal enum class CapturedTaskMediaKind(val displayName: String, val mimeType: String) {
    PHOTO("Camera photo.jpg", "image/jpeg"),
    MICROPHONE("Microphone clip.m4a", "audio/mp4"),
}

/** Owns a private, temporary native capture until it is attached or discarded. */
internal class CapturedTaskMedia(private val file: File, val kind: CapturedTaskMediaKind) {
    fun <T> transmit(upload: (String, String, Long, InputStream) -> T): T {
        try {
            val size = file.length()
            if (!file.isFile || size <= 0) throw IOException("No media was captured. Try again.")
            return file.inputStream().use { upload(kind.displayName, kind.mimeType, size, it) }
        } finally {
            discard()
        }
    }

    fun discard() {
        file.delete()
    }
}
