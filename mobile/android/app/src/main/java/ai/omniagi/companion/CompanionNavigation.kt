package ai.omniagi.companion

/** Local destinations only. Back never owns gateway/session/task cancellation. */
internal enum class CompanionScreen { PAIRING, CONNECTION, CHAT }
internal enum class CompanionBackTarget { HIDE_KEYBOARD, CONNECTION, BACKGROUND }

internal fun companionBackTarget(screen: CompanionScreen, keyboardVisible: Boolean): CompanionBackTarget = when {
    keyboardVisible -> CompanionBackTarget.HIDE_KEYBOARD
    screen == CompanionScreen.CHAT -> CompanionBackTarget.CONNECTION
    else -> CompanionBackTarget.BACKGROUND
}
