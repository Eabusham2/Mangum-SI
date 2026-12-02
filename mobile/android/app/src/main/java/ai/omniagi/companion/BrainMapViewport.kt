package ai.omniagi.companion

import android.content.Context
import android.graphics.Canvas
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.ViewConfiguration
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.FrameLayout
import android.widget.ScrollView
import kotlin.math.abs
import kotlin.math.roundToInt

internal class BrainMapViewportState(initialZoom: Int = DEFAULT_ZOOM) {
    var zoomPercent: Int = initialZoom.coerceIn(MIN_ZOOM, MAX_ZOOM)
        private set
    var x = 0
        private set
    var y = 0
        private set

    fun zoomTo(percent: Int) { zoomPercent = percent.coerceIn(MIN_ZOOM, MAX_ZOOM) }

    fun reset() {
        zoomTo(DEFAULT_ZOOM)
        x = 0
        y = 0
    }

    fun panTo(x: Int, y: Int, graphWidth: Int, graphHeight: Int, width: Int, height: Int) {
        this.x = x.coerceIn(0, (graphWidth - width).coerceAtLeast(0))
        this.y = y.coerceIn(0, (graphHeight - height).coerceAtLeast(0))
    }

    fun reframe(graphWidth: Int, graphHeight: Int, width: Int, height: Int) = panTo(x, y, graphWidth, graphHeight, width, height)

    companion object {
        const val MIN_ZOOM = 40
        const val MAX_ZOOM = 800
        const val DEFAULT_ZOOM = 100
    }
}

/** Keep the ordinary diagram views clipped in-place; zoom does not create a bitmap. */
internal class BrainMapViewport(context: Context, val state: BrainMapViewportState) : FrameLayout(context) {
    private val config = ViewConfiguration.get(context)
    private var pointer = -1
    private var lastX = 0f
    private var lastY = 0f
    private var dragging = false
    private val graphWidth get() = getChildAt(0)?.width ?: 0
    private val graphHeight get() = getChildAt(0)?.height ?: 0
    private val maxX get() = (graphWidth - width).coerceAtLeast(0)
    private val maxY get() = (graphHeight - height).coerceAtLeast(0)
    private val pannable get() = maxX > 0 || maxY > 0

    init {
        clipChildren = true
        clipToPadding = true
        isHorizontalScrollBarEnabled = true
        isVerticalScrollBarEnabled = true
        isFocusable = true
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_YES
        contentDescription = "Graph viewport"
    }

    fun resetViewport() {
        state.reset()
        super.scrollTo(0, 0)
    }

    override fun onLayout(changed: Boolean, left: Int, top: Int, right: Int, bottom: Int) {
        super.onLayout(changed, left, top, right, bottom)
        if (childCount != 0) {
            state.reframe(graphWidth, graphHeight, width, height)
            super.scrollTo(state.x, state.y)
        }
    }

    override fun scrollTo(x: Int, y: Int) {
        if (childCount == 0) return
        state.panTo(x, y, graphWidth, graphHeight, width, height)
        super.scrollTo(state.x, state.y)
    }

    override fun dispatchDraw(canvas: Canvas) {
        val save = canvas.save()
        canvas.clipRect(scrollX, scrollY, scrollX + width, scrollY + height)
        super.dispatchDraw(canvas)
        canvas.restoreToCount(save)
    }

    override fun computeHorizontalScrollRange(): Int = maxOf(width, graphWidth)
    override fun computeVerticalScrollRange(): Int = maxOf(height, graphHeight)

    private fun begin(event: MotionEvent) {
        pointer = event.getPointerId(0)
        lastX = event.x
        lastY = event.y
        dragging = false
        if (pannable) parent?.requestDisallowInterceptTouchEvent(true)
    }

    private fun finish() {
        pointer = -1
        dragging = false
        parent?.requestDisallowInterceptTouchEvent(false)
    }

    private fun changePointer(event: MotionEvent) {
        if (event.getPointerId(event.actionIndex) == pointer && event.pointerCount > 1) {
            val next = if (event.actionIndex == 0) 1 else 0
            pointer = event.getPointerId(next)
            lastX = event.getX(next)
            lastY = event.getY(next)
        }
    }

    private fun dragStarted(dx: Float, dy: Float): Boolean =
        (maxX > 0 && abs(dx) > config.scaledTouchSlop) || (maxY > 0 && abs(dy) > config.scaledTouchSlop)

    override fun onInterceptTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> begin(event)
            MotionEvent.ACTION_MOVE -> {
                val index = event.findPointerIndex(pointer)
                if (index >= 0 && dragStarted(lastX - event.getX(index), lastY - event.getY(index))) {
                    dragging = true
                    return true
                }
            }
            MotionEvent.ACTION_POINTER_UP -> changePointer(event)
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> finish()
        }
        return false
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                if (!pannable) return super.onTouchEvent(event)
                begin(event)
            }
            MotionEvent.ACTION_MOVE -> {
                val index = event.findPointerIndex(pointer)
                if (index >= 0) {
                    val x = event.getX(index)
                    val y = event.getY(index)
                    val dx = lastX - x
                    val dy = lastY - y
                    if (dragging || dragStarted(dx, dy)) {
                        dragging = true
                        scrollBy(dx.roundToInt(), dy.roundToInt())
                        lastX = x
                        lastY = y
                    }
                }
            }
            MotionEvent.ACTION_POINTER_UP -> changePointer(event)
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> finish()
        }
        return true
    }

    override fun onGenericMotionEvent(event: MotionEvent): Boolean {
        if (event.actionMasked == MotionEvent.ACTION_SCROLL && panBy(
                (-event.getAxisValue(MotionEvent.AXIS_HSCROLL) * config.scaledHorizontalScrollFactor).roundToInt(),
                (-event.getAxisValue(MotionEvent.AXIS_VSCROLL) * config.scaledVerticalScrollFactor).roundToInt())) return true
        return super.onGenericMotionEvent(event)
    }

    private fun panBy(dx: Int, dy: Int): Boolean {
        val x = scrollX
        val y = scrollY
        scrollBy(dx, dy)
        return x != scrollX || y != scrollY
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean = (when (keyCode) {
        KeyEvent.KEYCODE_DPAD_LEFT -> panBy(-width / 4, 0)
        KeyEvent.KEYCODE_DPAD_RIGHT -> panBy(width / 4, 0)
        KeyEvent.KEYCODE_DPAD_UP -> panBy(0, -height / 4)
        KeyEvent.KEYCODE_DPAD_DOWN -> panBy(0, height / 4)
        else -> false
    }) || super.onKeyDown(keyCode, event)

    override fun onInitializeAccessibilityNodeInfo(info: AccessibilityNodeInfo) {
        super.onInitializeAccessibilityNodeInfo(info)
        info.className = ScrollView::class.java.name
        info.isScrollable = pannable
        if (scrollX > 0) info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_LEFT)
        if (scrollX < maxX) info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_RIGHT)
        if (scrollY > 0) info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_UP)
        if (scrollY < maxY) info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_DOWN)
        if (scrollY > 0 || scrollX > 0) info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD)
        if (scrollY < maxY || scrollX < maxX) info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD)
    }

    override fun onInitializeAccessibilityEvent(event: AccessibilityEvent) {
        super.onInitializeAccessibilityEvent(event)
        event.isScrollable = pannable
        event.scrollX = scrollX
        event.scrollY = scrollY
        event.maxScrollX = maxX
        event.maxScrollY = maxY
    }

    override fun performAccessibilityAction(action: Int, arguments: android.os.Bundle?): Boolean {
        val moved = when (action) {
            AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_LEFT.id -> panBy(-width, 0)
            AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_RIGHT.id -> panBy(width, 0)
            AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_UP.id -> panBy(0, -height)
            AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_DOWN.id -> panBy(0, height)
            AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD.id -> panBy(0, -height) || panBy(-width, 0)
            AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD.id -> panBy(0, height) || panBy(width, 0)
            else -> false
        }
        return moved || super.performAccessibilityAction(action, arguments)
    }
}
