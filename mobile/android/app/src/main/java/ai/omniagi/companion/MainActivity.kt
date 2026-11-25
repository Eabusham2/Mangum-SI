package ai.omniagi.companion

import android.app.Activity
import android.content.Intent
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import org.json.JSONObject
import java.io.IOException
import java.util.ArrayDeque
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class MainActivity : Activity() {
    private val executor: ExecutorService = Executors.newCachedThreadPool()
    private val main = Handler(Looper.getMainLooper())
    private data class QueuedMessage(val brainId: String, val text: String)
    private val queuedMessages = ArrayDeque<QueuedMessage>()

    private lateinit var pairPanel: View
    private lateinit var chatPanel: View
    private lateinit var connectionPanel: View
    private lateinit var connectedSessionLabel: TextView
    private lateinit var backButton: Button
    private lateinit var returnToChatButton: Button
    private var screen = CompanionScreen.PAIRING
    private var nativeBackRegistration: Any? = null
    private lateinit var endpointInput: EditText
    private lateinit var codeInput: EditText
    private lateinit var pairButton: Button
    private lateinit var pairProgress: ProgressBar
    private lateinit var pairStatus: TextView
    private lateinit var identityLabel: TextView
    private lateinit var connectionBadge: TextView
    private lateinit var brainSpinner: Spinner
    private lateinit var disconnectButton: Button
    private lateinit var messageScroll: ScrollView
    private lateinit var messageList: LinearLayout
    private lateinit var liveStatus: TextView
    private lateinit var learnProgress: ProgressBar
    private lateinit var attachButton: Button
    private lateinit var messageInput: EditText
    private lateinit var sendButton: Button
    private lateinit var stopButton: Button
    private lateinit var loadEarlierButton: Button

    @Volatile private var client: OmniGatewayClient? = null
    private var brains: List<BrainItem> = emptyList()
    private var selectedBrain: BrainItem? = null
    private var loadedBrainId: String? = null
    private var chatActive = false
    private var activeTurnId: String? = null
    private var activeBrainId: String? = null
    private var turnOutcome: String? = null
    private var historyGeneration = 0L
    private var historyLoading = false
    private var historyRetryNeeded = false
    private var hasOlderMessages = false
    private var nextBeforeSequence: Long? = null
    private val displayedMessageIds = mutableSetOf<String>()
    private var cancelRequested = false
    private var stopAcknowledged = false
    private var currentBrainBubble: TextView? = null
    private var currentBrainText = StringBuilder()
    private var learningActive = false

    private val preferences by lazy {
        getSharedPreferences("omni-companion-session", MODE_PRIVATE)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()
        configureUi()
        if (Build.VERSION.SDK_INT >= 33) {
            nativeBackRegistration = Api33Back.register(this) { handleCompanionBack() }
        }
        restoreSession()
    }

    private fun bindViews() {
        pairPanel = findViewById(R.id.pairPanel)
        chatPanel = findViewById(R.id.chatPanel)
        connectionPanel = findViewById(R.id.connectionPanel)
        connectedSessionLabel = findViewById(R.id.connectedSessionLabel)
        backButton = findViewById(R.id.backButton)
        returnToChatButton = findViewById(R.id.returnToChatButton)
        endpointInput = findViewById(R.id.endpointInput)
        codeInput = findViewById(R.id.codeInput)
        pairButton = findViewById(R.id.pairButton)
        pairProgress = findViewById(R.id.pairProgress)
        pairStatus = findViewById(R.id.pairStatus)
        identityLabel = findViewById(R.id.identityLabel)
        connectionBadge = findViewById(R.id.connectionBadge)
        brainSpinner = findViewById(R.id.brainSpinner)
        disconnectButton = findViewById(R.id.disconnectButton)
        messageScroll = findViewById(R.id.messageScroll)
        messageList = findViewById(R.id.messageList)
        liveStatus = findViewById(R.id.liveStatus)
        learnProgress = findViewById(R.id.learnProgress)
        attachButton = findViewById(R.id.attachButton)
        messageInput = findViewById(R.id.messageInput)
        sendButton = findViewById(R.id.sendButton)
        stopButton = findViewById(R.id.stopButton)
        loadEarlierButton = findViewById(R.id.loadEarlierButton)
    }

    private fun configureUi() {
        backButton.setOnClickListener { handleCompanionBack() }
        returnToChatButton.setOnClickListener { showChatPanel() }
        pairButton.setOnClickListener { pair() }
        disconnectButton.setOnClickListener { disconnectLocally() }
        sendButton.setOnClickListener { sendOrQueue() }
        stopButton.setOnClickListener { stopCurrentTurn() }
        attachButton.setOnClickListener { chooseExperience() }
        loadEarlierButton.setOnClickListener {
            if (historyRetryNeeded) selectedBrain?.let { loadHistory(it) } else loadEarlierHistory()
        }
        messageInput.setOnEditorActionListener { _, actionId, event ->
            val send = actionId == EditorInfo.IME_ACTION_SEND ||
                (event?.keyCode == android.view.KeyEvent.KEYCODE_ENTER && event.isCtrlPressed)
            if (send) sendOrQueue()
            send
        }
        brainSpinner.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: android.widget.AdapterView<*>?,
                view: View?,
                position: Int,
                id: Long,
            ) {
                val brain = brains.getOrNull(position) ?: return
                if ((chatActive || learningActive || queuedMessages.isNotEmpty()) && selectedBrain?.id != brain.id) {
                    brains.indexOfFirst { it.id == selectedBrain?.id }.takeIf { it >= 0 }?.let { brainSpinner.setSelection(it) }
                    return
                }
                selectedBrain = brain
                identityLabel.text = "Same persistent brain · ${brain.name}"
                if (loadedBrainId != brain.id) loadHistory(brain)
            }

            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
        }
    }

    private fun restoreSession() {
        val endpoint = preferences.getString("endpoint", null)
        val token = preferences.getString("token", null)
        if (endpoint.isNullOrBlank() || token.isNullOrBlank()) {
            showPairPanel()
            return
        }
        endpointInput.setText(endpoint)
        val restored = runCatching { OmniGatewayClient(endpoint, token) }.getOrNull()
        if (restored == null) {
            clearSession()
            showPairPanel("Saved companion address was invalid. Pair again.")
            return
        }
        client = restored
        showChatPanel()
        loadBrains(restored, true)
    }

    private fun pair() {
        val endpoint = endpointInput.text.toString()
        val code = codeInput.text.toString()
        pairButton.isEnabled = false
        pairProgress.visibility = View.VISIBLE
        pairStatus.text = "Contacting Studio…"
        executor.execute {
            try {
                val pairingClient = OmniGatewayClient(endpoint)
                val deviceName = "${Build.MANUFACTURER} ${Build.MODEL}".trim()
                val session = pairingClient.pair(code, deviceName)
                preferences.edit()
                    .putString("endpoint", session.endpoint)
                    .putString("token", session.token)
                    .putString("deviceId", session.deviceId)
                    .apply()
                val pairedClient = OmniGatewayClient(session.endpoint, session.token)
                client = pairedClient
                main.post {
                    codeInput.text.clear()
                    pairProgress.visibility = View.GONE
                    pairButton.isEnabled = true
                    showChatPanel()
                    loadBrains(pairedClient, false)
                }
            } catch (error: Exception) {
                main.post {
                    pairProgress.visibility = View.GONE
                    pairButton.isEnabled = true
                    pairStatus.text = friendlyError(error)
                }
            }
        }
    }

    private fun loadBrains(gateway: OmniGatewayClient, restored: Boolean) {
        setStatus(if (restored) "Reconnecting to the same brain…" else "Loading your brain instances…")
        executor.execute {
            try {
                if (restored) gateway.verifyProtocol()
                val result = gateway.listBrains()
                main.post {
                    if (client !== gateway) return@post
                    brains = result
                    if (result.isEmpty()) {
                        setStatus("No ready brain exists in Studio yet.")
                        return@post
                    }
                    val adapter = ArrayAdapter(
                        this,
                        android.R.layout.simple_spinner_item,
                        result,
                    )
                    adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
                    brainSpinner.adapter = adapter
                    val previous = preferences.getString("brainId", null)
                    val position = result.indexOfFirst { it.id == previous }.takeIf { it >= 0 } ?: 0
                    brainSpinner.setSelection(position)
                    setStatus("Connected · the desktop and phone share one neural state")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway) return@post
                    if (error is GatewayException && error.status == 401) {
                        clearSession()
                        client = null
                        showPairPanel("This device pairing was revoked. Pair again in Studio.")
                    } else {
                        setStatus(friendlyError(error))
                    }
                }
            }
        }
    }

    private fun loadHistory(brain: BrainItem) {
        val gateway = client ?: return
        val generation = ++historyGeneration
        preferences.edit().putString("brainId", brain.id).apply()
        loadedBrainId = brain.id
        messageList.removeAllViews()
        displayedMessageIds.clear()
        historyLoading = true
        historyRetryNeeded = false
        hasOlderMessages = false
        nextBeforeSequence = null
        updateActivityControls()
        setStatus("Loading this brain's continuous conversation…")
        executor.execute {
            try {
                val page = gateway.messagePage(brain.id)
                main.post {
                    if (selectedBrain?.id != brain.id || client !== gateway || generation != historyGeneration) return@post
                    messageList.removeAllViews()
                    page.messages.forEach { if (displayedMessageIds.add(it.id)) appendMessage(it.role, it.content, false) }
                    hasOlderMessages = page.hasOlder
                    nextBeforeSequence = page.nextBeforeSequence
                    historyLoading = false
                    updateActivityControls()
                    setStatus("Ready · ${page.messages.size} persisted messages")
                    messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
                }
            } catch (error: Exception) {
                main.post {
                    if (selectedBrain?.id != brain.id || client !== gateway || generation != historyGeneration) return@post
                    historyLoading = false; historyRetryNeeded = true; updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun loadEarlierHistory() {
        if (historyLoading || chatActive || learningActive) return
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        val before = nextBeforeSequence ?: return
        val generation = historyGeneration
        historyLoading = true; updateActivityControls()
        executor.execute {
            try {
                val page = gateway.messagePage(brain.id, before)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brain.id || historyGeneration != generation || nextBeforeSequence != before) return@post
                    val height = messageList.height; val scroll = messageScroll.scrollY
                    var inserted = 0
                    page.messages.forEach { message ->
                        if (displayedMessageIds.add(message.id)) appendMessage(message.role, message.content, false, inserted++)
                    }
                    // Empty action-only ledger pages may still have an older cursor.
                    hasOlderMessages = page.hasOlder; nextBeforeSequence = page.nextBeforeSequence
                    historyLoading = false; updateActivityControls()
                    messageScroll.post { messageScroll.scrollTo(0, scroll + (messageList.height - height)) }
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brain.id || historyGeneration != generation) return@post
                    historyLoading = false; updateActivityControls(); setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun updateActivityControls() {
        brainSpinner.isEnabled = !chatActive && !learningActive && queuedMessages.isEmpty()
        sendButton.isEnabled = !historyLoading && selectedBrain?.readiness == "ready" && client != null
        sendButton.text = if (chatActive) "Queue" else "Send"
        loadEarlierButton.visibility = if (hasOlderMessages || historyRetryNeeded) View.VISIBLE else View.GONE
        loadEarlierButton.isEnabled = !historyLoading && !chatActive && !learningActive
        loadEarlierButton.text = if (historyRetryNeeded) "Retry conversation" else if (historyLoading) "Loading history…" else "Load earlier messages"
    }

    private fun sendOrQueue() {
        val text = messageInput.text.toString().trim()
        val brain = selectedBrain ?: return
        if (client == null || brain.readiness != "ready" || historyLoading) return
        if (chatActive) {
            if (text.isBlank()) return
            queuedMessages.addLast(QueuedMessage(activeBrainId ?: return, text))
            messageInput.text.clear()
            setStatus("Queued ${queuedMessages.size} message${if (queuedMessages.size == 1) "" else "s"} · current turn continues")
            return
        }
        if (text.isNotBlank()) { queuedMessages.addLast(QueuedMessage(brain.id, text)); messageInput.text.clear() }
        val next = queuedMessages.peekFirst() ?: return
        if (next.brainId != brain.id) { setStatus("Choose the queued message's brain before continuing."); return }
        queuedMessages.removeFirst()
        startChat(next.text)
    }

    private fun startChat(text: String) {
        val gateway = client ?: return
        val brain = selectedBrain ?: run {
            setStatus("Choose a ready brain first.")
            return
        }
        if (brain.readiness != "ready") {
            setStatus("This brain is still completing its initial learning.")
            return
        }
        chatActive = true
        activeBrainId = brain.id
        turnOutcome = null
        cancelRequested = false
        stopAcknowledged = false
        val turnId = UUID.randomUUID().toString()
        activeTurnId = turnId
        updateActivityControls()
        stopButton.isEnabled = true
        appendMessage("human", text, true)
        currentBrainText = StringBuilder()
        currentBrainBubble = appendMessage("brain", "", true)
        setStatus("Neural turn started…")
        executor.execute {
            var failure: Exception? = null
            try {
                gateway.streamChat(brain.id, text, turnId) { frame ->
                    main.post { if (client === gateway && activeBrainId == brain.id && activeTurnId == turnId) consumeFrame(frame) }
                }
            } catch (error: Exception) {
                failure = error
            }
            main.post { if (client === gateway && activeBrainId == brain.id && activeTurnId == turnId) finishChat(failure) }
        }
    }

    private fun consumeFrame(frame: ChatFrame) {
        when (frame) {
            is ChatFrame.Token -> {
                val follow = isNearBottom()
                currentBrainText.append(frame.delta)
                currentBrainBubble?.text = currentBrainText.toString()
                if (follow) messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
            }
            is ChatFrame.State -> {
                if (frame.state in setOf("no-reply", "steered", "stopped", "cancelled", "suspended", "detached")) turnOutcome = frame.state
                if (frame.state in setOf("stopped", "cancelled")) stopAcknowledged = true
                setStatus(frame.detail ?: when (frame.state) {
                    "started" -> "Neural activity settling…"
                    "complete" -> "Turn committed to the same brain"
                    "cancelled" -> "Turn stopped"
                    "no-reply" -> "Turn completed without a public reply"
                    "suspended", "detached" -> "Turn preserved · continue in Studio"
                    else -> frame.state.replaceFirstChar { it.uppercase() }
                })
            }
            is ChatFrame.Action -> setStatus(if (frame.state == "approval-required") "Approval required · review in Studio" else "${frame.label} · ${frame.state}")
            is ChatFrame.InputAccepted -> displayedMessageIds.add(frame.humanMessageId)
            is ChatFrame.ReplyCommitted -> {
                currentBrainText = StringBuilder(frame.content)
                currentBrainBubble?.text = frame.content
                setStatus(if (frame.pendingActions > 0) "Reply saved · actions continue" else "Reply saved")
            }
            is ChatFrame.Phase -> setStatus(frame.label)
            is ChatFrame.Preview -> {
                val percent = frame.progress?.let { " · ${(it * 100).roundToInt()}%" }.orEmpty()
                setStatus("${frame.label}$percent")
            }
            is ChatFrame.Result -> {
                currentBrainText = StringBuilder(frame.content)
                currentBrainBubble?.text = frame.content
                frame.generationEnd?.let { turnOutcome = it }
                if (frame.generationEnd in setOf("native-stop", "stopped", "cancelled")) stopAcknowledged = true
            }
            is ChatFrame.Failure -> {
                setStatus(frame.message)
                if (currentBrainText.isEmpty()) currentBrainBubble?.text = if (frame.cancelled) "Stopped." else frame.message
            }
        }
    }

    private fun finishChat(error: Exception?) {
        val stopWasRequested = cancelRequested
        val wasCancelled = stopAcknowledged || error is GatewayTurnException && error.cancelled
        chatActive = false
        activeTurnId = null
        val completedBrainId = activeBrainId
        activeBrainId = null
        stopButton.isEnabled = false
        currentBrainBubble = null
        if (turnOutcome in setOf("suspended", "detached", "steered")) {
            setStatus("Turn ${turnOutcome} · continue/review in Studio; queued messages were kept")
        } else if (error != null && !wasCancelled) {
            setStatus(friendlyError(error))
            if (currentBrainText.isEmpty()) appendActivityCard("The turn did not complete: ${friendlyError(error)}")
        } else if (wasCancelled) {
            setStatus("Turn stopped · ${queuedMessages.size} queued message(s) kept. Send continues the queue.")
        } else {
            setStatus(if (stopWasRequested) "Turn completed before Stop was confirmed; queued messages were kept"
                else if (turnOutcome == "no-reply") "Turn completed without a public reply" else "Ready${if (queuedMessages.isEmpty()) "" else " · opening queued message"}")
        }
        cancelRequested = false
        updateActivityControls()
        val next = queuedMessages.peekFirst()
        if (error == null && !stopWasRequested && !wasCancelled && turnOutcome !in setOf("suspended", "detached", "native-stop", "stopped", "cancelled", "steered") &&
            next != null && next.brainId == completedBrainId && selectedBrain?.id == completedBrainId) {
            queuedMessages.removeFirst(); startChat(next.text)
        }
    }

    private fun stopCurrentTurn() {
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val turnId = activeTurnId ?: return
        cancelRequested = true
        stopButton.isEnabled = false
        setStatus("Stop requested · awaiting Studio's turn acknowledgement…")
        executor.execute {
            try {
                val requested = gateway.cancel(brainId, turnId)
                main.post {
                    if (client !== gateway || activeBrainId != brainId || activeTurnId != turnId) return@post
                    setStatus(if (requested > 0) "Stop requested · waiting for the actual turn to settle"
                        else "No active matching turn was found; waiting for its terminal receipt")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || activeBrainId != brainId || activeTurnId != turnId) return@post
                    stopButton.isEnabled = true
                    setStatus("Stop not confirmed: ${friendlyError(error)}")
                }
            }
        }
    }

    private fun chooseExperience() {
        if (learningActive) return
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            // Preserve arbitrary provider MIME types, including .skill ZIPs.
        }
        startActivityForResult(intent, EXPERIENCE_REQUEST)
    }

    @Deprecated("Kept for API 26 compatibility with the framework picker")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != EXPERIENCE_REQUEST || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        runCatching {
            contentResolver.takePersistableUriPermission(
                uri,
                data.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        }
        learnExperience(uri)
    }

    private fun learnExperience(uri: Uri) {
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        val metadata = fileMetadata(uri)
        learningActive = true
        updateActivityControls()
        attachButton.isEnabled = false
        learnProgress.visibility = View.VISIBLE
        learnProgress.progress = 0
        setStatus("Reading ${metadata.name} without loading it all into RAM…")
        executor.execute {
            try {
                val input = contentResolver.openInputStream(uri)
                    ?: throw IOException("Android could not open this experience.")
                val result = gateway.uploadExperience(
                    brainId = brain.id,
                    fileName = metadata.name,
                    mimeType = metadata.mimeType,
                    declaredBytes = metadata.bytes,
                    input = input,
                ) { written, total ->
                    if (total != null && total > 0) {
                        val progress = ((written.toDouble() / total.toDouble()) * 100).roundToInt()
                            .coerceIn(0, 100)
                        main.post {
                            if (client !== gateway || selectedBrain?.id != brain.id || !learningActive) return@post
                            learnProgress.progress = progress
                            setStatus("Streaming ${metadata.name} · $progress%")
                        }
                    }
                }
                val receipt = OmniGatewayClient.experienceReceipt(result, metadata.name)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brain.id) return@post
                    appendActivityCard(receipt.summary)
                    setStatus(receipt.summary)
                    finishLearning()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brain.id) return@post
                    appendActivityCard("Learning outcome not confirmed. Review Studio before retrying: ${friendlyError(error)}")
                    setStatus(friendlyError(error))
                    finishLearning()
                }
            }
        }
    }

    private fun finishLearning() {
        learningActive = false
        updateActivityControls()
        attachButton.isEnabled = true
        learnProgress.visibility = View.GONE
    }

    private data class FileMetadata(val name: String, val bytes: Long?, val mimeType: String)

    private fun fileMetadata(uri: Uri): FileMetadata {
        var name = "mobile-experience"
        var bytes: Long? = null
        contentResolver.query(
            uri,
            arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
            null,
            null,
            null,
        )?.use { cursor ->
            if (cursor.moveToFirst()) {
                cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    .takeIf { it >= 0 }
                    ?.let { name = cursor.getString(it) ?: name }
                cursor.getColumnIndex(OpenableColumns.SIZE)
                    .takeIf { it >= 0 && !cursor.isNull(it) }
                    ?.let { bytes = cursor.getLong(it) }
            }
        }
        return FileMetadata(
            name = name,
            bytes = bytes,
            mimeType = contentResolver.getType(uri) ?: "application/octet-stream",
        )
    }

    private fun appendMessage(role: String, content: String, scroll: Boolean, insertAt: Int? = null): TextView {
        val wrapper = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = if (role == "human") Gravity.END else Gravity.START
            setPadding(0, dp(4), 0, dp(4))
        }
        val bubble = TextView(this).apply {
            text = content
            setTextColor(
                ContextCompat.getColor(
                    this@MainActivity,
                    if (role == "human") R.color.omni_on_accent else R.color.omni_text,
                ),
            )
            textSize = 14f
            setLineSpacing(0f, 1.12f)
            setPadding(dp(13), dp(10), dp(13), dp(10))
            maxWidth = (resources.displayMetrics.widthPixels * 0.86).roundToInt()
            background = GradientDrawable().apply {
                cornerRadius = dp(16).toFloat()
                setColor(
                    ContextCompat.getColor(
                        this@MainActivity,
                        if (role == "human") R.color.omni_human_bubble else R.color.omni_brain_bubble,
                    ),
                )
                if (role != "human") {
                    setStroke(dp(1), ContextCompat.getColor(this@MainActivity, R.color.omni_border))
                }
            }
            if (content.isBlank()) contentDescription = "Brain response streaming"
        }
        wrapper.addView(
            bubble,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )
        if (insertAt == null) messageList.addView(wrapper) else messageList.addView(wrapper, insertAt)
        if (scroll) messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
        return bubble
    }

    private fun appendActivityCard(content: String) {
        val card = TextView(this).apply {
            text = content
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.omni_muted))
            textSize = 10.5f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(11), dp(8), dp(11), dp(8))
            background = GradientDrawable().apply {
                cornerRadius = dp(10).toFloat()
                setColor(ContextCompat.getColor(this@MainActivity, R.color.omni_accent_soft))
            }
        }
        val wrapper = LinearLayout(this).apply {
            gravity = Gravity.START
            setPadding(0, dp(4), 0, dp(4))
            addView(card)
        }
        messageList.addView(wrapper)
        messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun isNearBottom(): Boolean {
        val child = messageScroll.getChildAt(0) ?: return true
        return child.bottom - (messageScroll.height + messageScroll.scrollY) < dp(72)
    }

    private fun showPairPanel(message: String = "") {
        screen = CompanionScreen.PAIRING
        pairPanel.visibility = View.VISIBLE
        chatPanel.visibility = View.GONE
        connectionPanel.visibility = View.GONE
        connectionBadge.text = "OFFLINE"
        identityLabel.text = "Same persistent brain · companion disconnected"
        pairStatus.text = message
    }

    private fun showChatPanel() {
        if (client == null) { showPairPanel(); return }
        screen = CompanionScreen.CHAT
        pairPanel.visibility = View.GONE
        connectionPanel.visibility = View.GONE
        chatPanel.visibility = View.VISIBLE
        connectionBadge.text = "PAIRED"
    }

    private fun showConnectionPanel() {
        screen = CompanionScreen.CONNECTION
        pairPanel.visibility = View.GONE
        chatPanel.visibility = View.GONE
        connectionPanel.visibility = View.VISIBLE
        connectionBadge.text = "PAIRED"
        connectedSessionLabel.text = "${selectedBrain?.name ?: "Studio"}\n${endpointInput.text}\n\nYour connection and ongoing work stay active."
        returnToChatButton.requestFocus()
    }

    /** Shared by the visible button and committed native Back invocation.
     * Dialogs, spinner popups and the file-picker activity retain their own
     * native Back handling before this Activity receives an invocation.
     */
    private fun handleCompanionBack() {
        val root = findViewById<View>(R.id.root)
        val keyboardVisible = ViewCompat.getRootWindowInsets(root)?.isVisible(WindowInsetsCompat.Type.ime()) == true
        when (companionBackTarget(screen, keyboardVisible)) {
            CompanionBackTarget.HIDE_KEYBOARD -> WindowInsetsControllerCompat(window, root).hide(WindowInsetsCompat.Type.ime())
            CompanionBackTarget.CONNECTION -> showConnectionPanel()
            // Root Back backgrounds this single-activity companion, keeping
            // its client, message views, draft, queue and running work alive.
            CompanionBackTarget.BACKGROUND -> moveTaskToBack(true)
        }
    }

    @Deprecated("Framework fallback only on API 26–32; newer Android uses OnBackInvokedDispatcher")
    override fun onBackPressed() {
        if (Build.VERSION.SDK_INT < 33) handleCompanionBack() else super.onBackPressed()
    }

    /** Isolate all API-33 symbols from class loading on older devices. Default
     * priority leaves IME and native popup/drawer handling ahead of app routes.
     */
    @android.annotation.TargetApi(33)
    private object Api33Back {
        fun register(activity: Activity, onBack: () -> Unit): Any {
            val callback = android.window.OnBackInvokedCallback { onBack() }
            activity.onBackInvokedDispatcher.registerOnBackInvokedCallback(
                android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT, callback,
            )
            return callback
        }

        fun unregister(activity: Activity, callback: Any) {
            activity.onBackInvokedDispatcher.unregisterOnBackInvokedCallback(callback as android.window.OnBackInvokedCallback)
        }
    }

    private fun disconnectLocally() {
        client?.disconnectActiveChat()
        client = null
        clearSession()
        brains = emptyList()
        selectedBrain = null
        loadedBrainId = null
        historyGeneration++; historyLoading = false; historyRetryNeeded = false; hasOlderMessages = false; nextBeforeSequence = null
        queuedMessages.clear()
        chatActive = false
        activeTurnId = null; activeBrainId = null; learningActive = false
        updateActivityControls()
        showPairPanel("Local pairing removed. Revoke this device in Studio if it should never reconnect.")
    }

    private fun clearSession() {
        preferences.edit().clear().apply()
    }

    private fun setStatus(value: String) {
        liveStatus.text = value
    }

    private fun friendlyError(error: Exception): String = when (error) {
        is GatewayException -> error.message ?: "Studio rejected the request."
        is IllegalArgumentException -> error.message ?: "Check the companion address and code."
        else -> error.message?.takeIf { it.isNotBlank() }
            ?: "Could not reach Studio. Keep it open and check the companion address."
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

    override fun onDestroy() {
        if (Build.VERSION.SDK_INT >= 33) nativeBackRegistration?.let { Api33Back.unregister(this, it) }
        client?.disconnectActiveChat()
        executor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        private const val EXPERIENCE_REQUEST = 7101
    }
}
