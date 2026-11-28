package ai.omniagi.companion

import java.io.ByteArrayOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import kotlin.math.roundToInt

/** Only one OS picker result may arrive; cancel invalidates its owner without reusing its slot. */
internal class LiveScreenConsent<Owner : Any, Grant : Any> {
    private data class Approval<Owner, Grant>(val owner: Owner, val grant: Grant, val at: Long)

    private var awaitingResult = false
    private var requesting: Owner? = null
    private var approved: Approval<Owner, Grant>? = null
    val pending: Boolean get() = awaitingResult || approved != null

    fun request(owner: Owner): Boolean {
        if (pending) return false
        awaitingResult = true
        requesting = owner
        return true
    }

    fun resolve(grant: Grant?, now: Long): Owner? {
        if (!awaitingResult) return null
        awaitingResult = false
        val owner = requesting.also { requesting = null } ?: return null
        if (grant != null) approved = Approval(owner, grant, now)
        return owner
    }

    fun take(owner: Owner?, foreground: Boolean, now: Long): Grant? {
        if (!foreground) return null
        val result = approved.also { approved = null } ?: return null
        return result.grant.takeIf { owner == result.owner && now - result.at in 0..5_000 }
    }

    fun discardApproved() { approved = null }

    fun cancel() {
        requesting = null
        discardApproved()
    }
}

internal data class LiveScreenSize(val width: Int, val height: Int)

private const val MAX_PROJECTION_EDGE = LiveObservationSource.WIDTH

private fun fitLiveScreen(width: Int, height: Int, maxWidth: Int, maxHeight: Int, upscale: Boolean): LiveScreenSize {
    val ratio = minOf(maxWidth.toDouble() / width, maxHeight.toDouble() / height)
    val scale = if (upscale) ratio else minOf(1.0, ratio)
    return LiveScreenSize((width * scale).roundToInt().coerceIn(1, maxWidth),
        (height * scale).roundToInt().coerceIn(1, maxHeight))
}

internal fun boundedLiveScreenSize(width: Int, height: Int): LiveScreenSize {
    require(width > 0 && height > 0) { "Android returned an invalid screen size." }
    return fitLiveScreen(width, height, MAX_PROJECTION_EDGE, MAX_PROJECTION_EDGE, upscale = false)
}

/** Read only the actual RGBA crop; put it on the exact negotiated PNG canvas without distortion. */
internal fun liveScreenPixels(
    buffer: ByteBuffer, rowStride: Int, pixelStride: Int, left: Int, top: Int, width: Int, height: Int,
    outputWidth: Int, outputHeight: Int,
): IntArray? {
    if (rowStride <= 0 || pixelStride < 4 || left !in 0 until MAX_PROJECTION_EDGE || top !in 0 until MAX_PROJECTION_EDGE ||
        width !in 1..MAX_PROJECTION_EDGE - left || height !in 1..MAX_PROJECTION_EDGE - top ||
        outputWidth !in 1..LiveObservationSource.WIDTH || outputHeight !in 1..LiveObservationSource.HEIGHT) return null
    val base = buffer.position()
    val rowEnd = (left.toLong() + width - 1) * pixelStride + 4
    val imageEnd = base + (top.toLong() + height - 1) * rowStride + rowEnd
    if (rowEnd > rowStride || imageEnd > buffer.limit()) return null

    val fitted = fitLiveScreen(width, height, outputWidth, outputHeight, upscale = true)
    val xOrigin = (outputWidth - fitted.width) / 2
    val yOrigin = (outputHeight - fitted.height) / 2
    val black = 0xff000000.toInt()
    val result = IntArray(outputWidth * outputHeight) { black }
    for (y in 0 until fitted.height) {
        val rowBase = base + (top + (2 * y + 1) * height / (2 * fitted.height)) * rowStride
        val outputBase = (yOrigin + y) * outputWidth + xOrigin
        for (x in 0 until fitted.width) {
            val offset = rowBase + (left + (2 * x + 1) * width / (2 * fitted.width)) * pixelStride
            val r = buffer.get(offset).toInt() and 0xff
            val g = buffer.get(offset + 1).toInt() and 0xff
            val b = buffer.get(offset + 2).toInt() and 0xff
            result[outputBase + x] = black or (r shl 16) or (g shl 8) or b
        }
    }
    return result
}

internal fun liveScreenPngPacket(maxPacketBytes: Int, encode: (OutputStream) -> Boolean): ByteArray? {
    val limit = minOf(maxPacketBytes, 4 * LiveObservationSource.WIDTH * LiveObservationSource.HEIGHT + 8192)
    if (limit < 24) return null
    val output = object : ByteArrayOutputStream(minOf(limit, 8192)) {
        var overflow = false
        override fun write(value: Int) {
            if (overflow || size() == limit) overflow = true else super.write(value)
        }
        override fun write(value: ByteArray, offset: Int, length: Int) {
            if (overflow || length > limit - size()) overflow = true else super.write(value, offset, length)
        }
    }
    return if (encode(output) && !output.overflow && output.size() >= 24) output.toByteArray() else null
}
