package ai.omniagi.companion

data class MobileGeneratedArtifact(val id: String, val modality: String, val mimeType: String, val bytes: Long,
    val createdAt: String, val available: Boolean, val playbackId: String?) {
    val suffix: String? get() = suffixes[mimeType]
    val canDownload: Boolean get() = available && playbackId != null && bytes in 1L..MAX_BYTES &&
        mimeType.startsWith("$modality/") && suffix != null

    companion object {
        const val MAX_BYTES = 1_073_741_824L
        internal val suffixes = mapOf("image/png" to "png", "image/jpeg" to "jpg", "image/webp" to "webp", "image/gif" to "gif",
            "audio/wav" to "wav", "audio/wave" to "wav", "audio/x-wav" to "wav", "audio/mpeg" to "mp3", "audio/mp4" to "m4a",
            "audio/ogg" to "ogg", "audio/opus" to "opus", "audio/flac" to "flac", "audio/webm" to "webm", "audio/aac" to "aac",
            "video/mp4" to "mp4", "video/webm" to "webm", "video/quicktime" to "mov", "video/x-matroska" to "mkv")

        internal fun matchesType(header: ByteArray, mimeType: String): Boolean {
            fun bytes(vararg values: Int) = values.size <= header.size && values.indices.all { (header[it].toInt() and 0xff) == values[it] }
            fun text(pattern: String, offset: Int = 0) = offset + pattern.length <= header.size &&
                pattern.indices.all { header[offset + it].toInt() == pattern[it].code }
            val ebml = bytes(0x1a, 0x45, 0xdf, 0xa3)
            val next = header.getOrNull(1)?.toInt()?.and(0xff) ?: 0
            return when (mimeType) {
                "image/png" -> bytes(137, 80, 78, 71, 13, 10, 26, 10)
                "image/jpeg" -> bytes(0xff, 0xd8, 0xff)
                "image/gif" -> text("GIF87a") || text("GIF89a")
                "image/webp" -> text("RIFF") && text("WEBP", 8)
                "audio/wav", "audio/wave", "audio/x-wav" -> (text("RIFF") || text("RF64")) && text("WAVE", 8)
                "audio/ogg", "audio/opus" -> text("OggS")
                "audio/flac" -> text("fLaC")
                "audio/mpeg" -> text("ID3") || bytes(0xff) && (next and 0xe0) == 0xe0 && (next and 0x06) != 0
                "audio/aac" -> bytes(0xff) && (next and 0xf6) == 0xf0
                "audio/mp4", "video/mp4", "video/quicktime" -> text("ftyp", 4)
                "audio/webm", "video/webm" -> ebml && header.indices.any { text("webm", it) }
                "video/x-matroska" -> ebml && header.indices.any { text("matroska", it) }
                else -> false
            }
        }
    }
}

data class MobileGeneratedMediaPage(val artifacts: List<MobileGeneratedArtifact>, val nextCursor: String?)
