package ai.omniagi.companion

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.MediaRecorder
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.DocumentsContract
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.util.DisplayMetrics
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
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.ArrayDeque
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class CompanionCaptureProvider : FileProvider()

class MainActivity : Activity() {
    private val executor: ExecutorService = Executors.newCachedThreadPool()
    private val main = Handler(Looper.getMainLooper())
    private data class QueuedMessage(val brainId: String, val text: String)
    private data class PendingBackup(val gateway: OmniGatewayClient, val brainId: String, val mode: MobileBackupMode)
    private data class GalleryOwner(val gateway: OmniGatewayClient, val brainId: String, val epoch: Long)
    private data class PendingGallerySave(val owner: GalleryOwner, val file: File, val bytes: Long)
    private var pendingGallerySave: PendingGallerySave? = null
    private data class CaptureTarget(val gateway: OmniGatewayClient, val brainId: String)
    private data class VoiceTurn(val id: String, val ticket: Long, var result: String? = null)
    private data class ApprovedVoiceStart(val target: CaptureTarget, val allowSpokenInterrupt: Boolean)
    private data class PendingCamera(val target: CaptureTarget, val media: CapturedTaskMedia, val uri: Uri)
    private data class ActiveMicrophone(val target: CaptureTarget, val media: CapturedTaskMedia, val recorder: MediaRecorder)
    private val queuedMessages = ArrayDeque<QueuedMessage>()
    private var pendingCamera: PendingCamera? = null
    private var activeMicrophone: ActiveMicrophone? = null
    private var recordingDialog: AlertDialog? = null
    private var captureReview: CapturedTaskMedia? = null
    private var captureReviewDialog: AlertDialog? = null
    private val microphoneLimit = Runnable { stopMicrophone() }
    private var liveObservation: ForegroundLiveObservation? = null
    private var liveStage: ForegroundLiveObservation.Stage? = null
    private var liveConsent: AlertDialog? = null
    private val screenConsent = LiveScreenConsent<CaptureTarget, Intent>()
    private var resumed = false
    private var topResumed = false
    private var voiceTurn: VoiceTurn? = null
    private var approvedVoiceStart: ApprovedVoiceStart? = null
    private var voiceCheckEpoch = 0L
    private var nextVoiceCheck: Runnable? = null
    private val voice = VoiceConversation { stage, notice ->
        if (stage == VoiceConversation.Stage.IDLE) endVoiceChecks()
        showVoiceNotice(notice ?: when (stage) {
            VoiceConversation.Stage.IDLE -> null
            VoiceConversation.Stage.OPENING -> "Opening voice…"
            VoiceConversation.Stage.LISTENING -> "Listening"
            VoiceConversation.Stage.WAITING -> "Waiting for Studio…"
            VoiceConversation.Stage.SPEAKING -> "Reading reply"
            VoiceConversation.Stage.INTERRUPTING -> "Opening microphone…"
        })
        updateActivityControls()
    }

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
    private lateinit var attachTaskButton: Button
    private lateinit var liveObservationButton: Button
    private lateinit var liveObservationStatus: TextView
    private lateinit var voiceConversationButton: Button
    private lateinit var interruptVoicePlaybackButton: Button
    private lateinit var voiceConversationStatus: TextView
    private lateinit var importBackupButton: Button
    private lateinit var buildOnHostButton: Button
    private lateinit var mergeOnHostButton: Button
    private lateinit var taskFilesButton: Button
    private lateinit var messageInput: EditText
    private lateinit var sendButton: Button
    private lateinit var stopButton: Button
    private lateinit var resumeButton: Button
    private lateinit var bestWorkButton: Button
    private lateinit var bestWorkPanel: View
    private lateinit var bestWorkBranch: Spinner
    private lateinit var bestWorkPreview: TextView
    private lateinit var bestWorkSteer: Button
    private lateinit var reviewToolButton: Button
    private lateinit var questionsButton: Button
    private lateinit var brainControlsButton: Button
    private lateinit var brainMapButton: Button
    private lateinit var pauseTurnButton: Button
    private lateinit var steerTurnButton: Button
    private lateinit var loadEarlierButton: Button

    @Volatile private var client: OmniGatewayClient? = null
    private var brains: List<BrainItem> = emptyList()
    private var selectedBrain: BrainItem? = null
    private var loadedBrainId: String? = null
    private var chatActive = false
    private var checkingResume = false
    private var bestWork: ChatFrame.BestWork? = null
    private var branchIndices: List<Int> = emptyList()
    private var steeringBestWork = false
    private val pendingToolReviews = linkedSetOf<String>()
    private var reviewingTool = false
    private var openedToolReview: MobileToolReview? = null
    private var toolReviewDialog: android.app.AlertDialog? = null
    private var checkingQuestions = false
    private var questionDialog: android.app.AlertDialog? = null
    private var checkingInstance = false
    private var instanceDialog: android.app.AlertDialog? = null
    private val accessControls by lazy {
        CompanionAccessControls(this, executor, main, ::setStatus, ::friendlyError) { instanceDialog = it }
    }
    private var evolutionRequestId = 0L
    private var agentRequestId = 0L
    private var brainSettingsRequestId = 0L
    private var galleryEpoch = 0L
    private var checkingMap = false
    private var pausingTurn = false
    private var warmingTurnId: String? = null
    private var mapDialog: android.app.AlertDialog? = null
    private var uploadingTaskFile = false
    private var copyingBackup = false
    private var buildingOnHost = false
    private var preparingBuildFiles = false
    private val buildMaterials = mutableListOf<MobileBuildMaterial>()
    private var buildMaterialLabel: TextView? = null
    private var mergingOnHost = false
    private var checkingMergeOperations = false
    private var pendingBackup: PendingBackup? = null
    private val draftTaskFiles = mutableListOf<MobileTaskFile>()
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
        attachTaskButton = findViewById(R.id.attachTaskButton)
        liveObservationButton = findViewById(R.id.liveObservationButton)
        liveObservationStatus = findViewById(R.id.liveObservationStatus)
        voiceConversationButton = findViewById(R.id.voiceConversationButton)
        interruptVoicePlaybackButton = findViewById(R.id.interruptVoicePlaybackButton)
        voiceConversationStatus = findViewById(R.id.voiceConversationStatus)
        importBackupButton = findViewById(R.id.importBackupButton)
        buildOnHostButton = findViewById(R.id.buildOnHostButton)
        mergeOnHostButton = findViewById(R.id.mergeOnHostButton)
        taskFilesButton = findViewById(R.id.taskFilesButton)
        messageInput = findViewById(R.id.messageInput)
        sendButton = findViewById(R.id.sendButton)
        stopButton = findViewById(R.id.stopButton)
        resumeButton = findViewById(R.id.resumeButton)
        bestWorkButton = findViewById(R.id.bestWorkButton)
        bestWorkPanel = findViewById(R.id.bestWorkPanel)
        bestWorkBranch = findViewById(R.id.bestWorkBranch)
        bestWorkPreview = findViewById(R.id.bestWorkPreview)
        bestWorkPreview.movementMethod = android.text.method.ScrollingMovementMethod()
        bestWorkSteer = findViewById(R.id.bestWorkSteer)
        reviewToolButton = findViewById(R.id.reviewToolButton)
        questionsButton = findViewById(R.id.questionsButton)
        brainControlsButton = findViewById(R.id.brainControlsButton)
        brainMapButton = findViewById(R.id.brainMapButton)
        pauseTurnButton = findViewById(R.id.pauseTurnButton)
        steerTurnButton = findViewById(R.id.steerTurnButton)
        loadEarlierButton = findViewById(R.id.loadEarlierButton)
    }

    private fun configureUi() {
        backButton.setOnClickListener { handleCompanionBack() }
        returnToChatButton.setOnClickListener { showChatPanel() }
        pairButton.setOnClickListener { pair() }
        disconnectButton.setOnClickListener { disconnectLocally() }
        sendButton.setOnClickListener { sendOrQueue() }
        stopButton.setOnClickListener { stopCurrentTurn() }
        resumeButton.setOnClickListener { resumeSavedTurn() }
        bestWorkButton.setOnClickListener {
            bestWorkPanel.visibility = if (bestWorkPanel.visibility == View.VISIBLE) View.GONE else View.VISIBLE
            updateBestWorkPreview()
        }
        bestWorkBranch.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                updateBestWorkPreview()
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
        }
        bestWorkSteer.setOnClickListener { sendBestWorkSteer() }
        reviewToolButton.setOnClickListener { openToolReview() }
        questionsButton.setOnClickListener { openQuestions() }
        brainControlsButton.setOnClickListener { inspectInstance() }
        brainMapButton.setOnClickListener { openBrainMap() }
        pauseTurnButton.setOnClickListener { pauseTurn() }
        steerTurnButton.setOnClickListener { steerReply() }
        attachButton.setOnClickListener { chooseExperience() }
        attachTaskButton.setOnClickListener { chooseTaskAttachment() }
        liveObservationButton.setOnClickListener {
            if (liveObservation == null) chooseLiveObservation() else stopLiveObservation()
        }
        voiceConversationButton.setOnClickListener {
            if (voice.isBusy) stopVoiceByUser() else chooseVoice()
        }
        interruptVoicePlaybackButton.setOnClickListener { voice.interruptPlayback() }
        importBackupButton.setOnClickListener { chooseBackupImport() }
        buildOnHostButton.setOnClickListener { showBuildOnHost() }
        mergeOnHostButton.setOnClickListener { showMergeOnHost() }
        taskFilesButton.setOnClickListener { showTaskFiles() }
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
                if ((chatActive || learningActive || queuedMessages.isNotEmpty() || draftTaskFiles.isNotEmpty()) && selectedBrain?.id != brain.id) {
                    brains.indexOfFirst { it.id == selectedBrain?.id }.takeIf { it >= 0 }?.let { brainSpinner.setSelection(it) }
                    return
                }
                if (selectedBrain?.id != brain.id) {
                    stopLiveObservation()
                    stopVoiceAudio()
                    showVoiceNotice(null)
                    liveObservationStatus.visibility = View.GONE
                    showBestWork(null); resetQuestions(); resetInstanceControls(); resetBrainMap(); clearToolReview()
                }
                selectedBrain = brain
                identityLabel.text = "Same persistent brain · ${brain.displayName}"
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
                    if (result.none { it.id == selectedBrain?.id && it.readiness == "ready" }) stopVoiceAudio()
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
        brainSpinner.isEnabled = !chatActive && !learningActive && queuedMessages.isEmpty() && draftTaskFiles.isEmpty()
        sendButton.isEnabled = !historyLoading && !uploadingTaskFile && selectedBrain?.readiness == "ready" && client != null
        sendButton.text = if (chatActive) "Queue" else "Send"
        resumeButton.isEnabled = !historyLoading && !chatActive && !checkingResume && !learningActive &&
            selectedBrain?.readiness == "ready" && client != null
        questionsButton.isEnabled = !checkingQuestions && selectedBrain?.readiness == "ready" && client != null
        brainControlsButton.isEnabled = !checkingInstance && selectedBrain?.readiness == "ready" && client != null
        brainMapButton.isEnabled = !checkingMap && selectedBrain?.readiness == "ready" && client != null
        pauseTurnButton.visibility = if (chatActive) View.VISIBLE else View.GONE
        pauseTurnButton.isEnabled = !pausingTurn && !cancelRequested && warmingTurnId == null
        steerTurnButton.visibility = if (chatActive) View.VISIBLE else View.GONE
        steerTurnButton.isEnabled = !pausingTurn && !cancelRequested && warmingTurnId == null
        attachTaskButton.isEnabled = taskCaptureTarget() != null
        updateLiveObservationControl()
        updateVoiceControl()
        taskFilesButton.visibility = if (draftTaskFiles.isEmpty()) View.GONE else View.VISIBLE
        taskFilesButton.text = "Task attachments (${draftTaskFiles.size})"
        taskFilesButton.isEnabled = !chatActive && !learningActive
        val canManageLibrary = !copyingBackup && !buildingOnHost && !preparingBuildFiles && !mergingOnHost && !chatActive && !learningActive && client != null
        importBackupButton.isEnabled = canManageLibrary
        buildOnHostButton.isEnabled = canManageLibrary
        mergeOnHostButton.isEnabled = canManageLibrary || mergingOnHost
        loadEarlierButton.visibility = if (hasOlderMessages || historyRetryNeeded) View.VISIBLE else View.GONE
        loadEarlierButton.isEnabled = !historyLoading && !chatActive && !learningActive
        loadEarlierButton.text = if (historyRetryNeeded) "Retry conversation" else if (historyLoading) "Loading history…" else "Load earlier messages"
    }

    private fun sendOrQueue() {
        if (uploadingTaskFile) return
        val text = messageInput.text.toString().trim()
        val brain = selectedBrain ?: return
        if (client == null || brain.readiness != "ready" || historyLoading) return
        if (text.isNotBlank() || queuedMessages.isNotEmpty()) stopVoiceAudio()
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

    private fun resumeSavedTurn() {
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        if (chatActive || checkingResume || learningActive || historyLoading || brain.readiness != "ready") return
        stopVoiceAudio()
        checkingResume = true
        updateActivityControls()
        executor.execute {
            val result = runCatching { gateway.savedTurn(brain.id) }
            main.post {
                if (client !== gateway) return@post
                checkingResume = false
                updateActivityControls()
                if (selectedBrain?.id != brain.id || chatActive || learningActive) return@post
                result.fold(onSuccess = { saved ->
                    if (saved == null) setStatus("No detached saved reply is ready to resume.") else startChat("", saved)
                }, onFailure = { error ->
                    setStatus(if (error is Exception) friendlyError(error) else "The saved reply could not be checked.")
                })
            }
        }
    }

    private fun startChat(text: String, resuming: SavedTurnResume? = null, voiceTicket: Long? = null) {
        if (uploadingTaskFile) return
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
        showBestWork(null)
        activeBrainId = brain.id
        turnOutcome = null
        cancelRequested = false
        stopAcknowledged = false
        val turnId = resuming?.turnId ?: UUID.randomUUID().toString()
        if (voiceTicket == null) stopVoiceAudio()
        voiceTurn = voiceTicket?.let { VoiceTurn(turnId, it) }
        pausingTurn = false
        val attachmentIds = if (resuming == null && voiceTicket == null) draftTaskFiles.map { it.id } else emptyList()
        activeTurnId = turnId
        updateActivityControls()
        stopButton.isEnabled = true
        if (resuming == null) appendMessage("human", text, true)
        val replyTag = "reply:$turnId"
        currentBrainBubble = messageList.findViewWithTag<TextView>(replyTag)
            ?: appendMessage("brain", "", true).apply { tag = replyTag }
        currentBrainText = StringBuilder(currentBrainBubble?.text ?: "")
        setStatus(when {
            resuming == null -> "Neural turn started…"
            resuming.executionId != null -> "Resuming the inherited saved reply on Studio…"
            else -> "Resuming the saved reply…"
        })
        executor.execute {
            var failure: Exception? = null
            try {
                val onFrame: (ChatFrame) -> Unit = { frame ->
                    main.post { if (client === gateway && activeBrainId == brain.id && activeTurnId == turnId) consumeFrame(frame) }
                }
                if (resuming == null) gateway.streamChat(brain.id, text, turnId, attachmentIds, onFrame = onFrame)
                else gateway.resumeTurn(brain.id, resuming, onFrame)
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
            is ChatFrame.AttachmentsBound -> {
                draftTaskFiles.removeAll { it.id in frame.ids }
                updateActivityControls()
            }
            is ChatFrame.ResumedPrefix -> {
                if (frame.reset) currentBrainText.setLength(0)
                currentBrainText.append(frame.text)
                currentBrainBubble?.text = currentBrainText.toString()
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
            is ChatFrame.Action -> {
                if (frame.state in setOf("approval-required", "review-in-studio")) stopVoiceAudio("Voice stopped for a review in Studio.")
                frame.toolEventId?.let { id ->
                    if (frame.state == "approval-required") pendingToolReviews.add(id)
                    else {
                        pendingToolReviews.remove(id)
                        if (openedToolReview?.actionEventId == id) toolReviewDialog?.dismiss()
                    }
                }
                setStatus(if (frame.state == "approval-required") {
                    if (frame.toolEventId == null) "Approval required · review in Studio" else "Tool approval needed"
                } else if (frame.state == "review-in-studio") frame.label
                else "${frame.label} · ${frame.state}")
                updateToolReviewButton()
            }
            is ChatFrame.InputAccepted -> displayedMessageIds.add(frame.humanMessageId)
            is ChatFrame.ReplyCommitted -> {
                currentBrainText = StringBuilder(frame.content)
                currentBrainBubble?.text = frame.content
                setStatus(if (frame.pendingActions > 0) "Reply saved · actions continue" else "Reply saved")
            }
            is ChatFrame.Phase -> setStatus(frame.label)
            is ChatFrame.BestWork -> showBestWork(frame)
            is ChatFrame.Preview -> {
                val percent = frame.progress?.let { " · ${(it * 100).roundToInt()}%" }.orEmpty()
                setStatus("${frame.label}$percent")
            }
            is ChatFrame.Result -> {
                currentBrainText = StringBuilder(frame.content)
                currentBrainBubble?.text = frame.content
                voiceTurn?.takeIf { it.id == activeTurnId }?.result = frame.content
                frame.generationEnd?.let { turnOutcome = it }
                if (frame.generationEnd in setOf("native-stop", "stopped", "cancelled")) stopAcknowledged = true
            }
            is ChatFrame.Failure -> {
                stopVoiceAudio("Voice stopped without a completed reply. Check chat before restarting.")
                setStatus(frame.message)
                if (currentBrainText.isEmpty()) currentBrainBubble?.text = if (frame.cancelled) "Stopped." else frame.message
            }
        }
    }

    private fun showBestWork(frame: ChatFrame.BestWork?) {
        val previous = bestWork
        bestWork = if (frame != null && previous != null && previous.episodeId == frame.episodeId && frame.branches == null) {
            frame.copy(branches = previous.branches)
        } else frame
        if (frame == null) {
            bestWorkButton.visibility = View.GONE
            bestWorkPanel.visibility = View.GONE
            branchIndices = emptyList()
            steeringBestWork = false
            return
        }
        bestWorkButton.visibility = View.VISIBLE
        bestWorkButton.text = "Best Work ${frame.completed}/${frame.total}"
        val choices = listOf(-1) + bestWork?.branches.orEmpty().map { it.index }
        if (branchIndices != choices || previous?.episodeId != frame.episodeId) {
            val target = branchIndices.getOrNull(bestWorkBranch.selectedItemPosition)
            branchIndices = choices
            bestWorkBranch.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item,
                choices.map { if (it < 0) "All branches" else "Branch ${it + 1}" })
            bestWorkBranch.setSelection(if (previous?.episodeId == frame.episodeId && target != null) choices.indexOf(target).coerceAtLeast(0) else 0)
        }
        updateBestWorkPreview()
    }

    private fun resetBrainMap() {
        mapDialog?.dismiss()
        mapDialog = null
        checkingMap = false
    }

    private fun openBrainMap(regionId: String? = null, cursor: String? = null) {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (checkingMap) return
        checkingMap = true
        updateActivityControls()
        executor.execute {
            try {
                val page = gateway.brainMap(brainId, regionId, cursor)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingMap = false
                    updateActivityControls()
                    showBrainMap(page)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingMap = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showBrainMap(page: MobileBrainMapPage) {
        val builder = android.app.AlertDialog.Builder(this).setTitle("Brain Map").setNegativeButton("Close", null)
        if (!page.available || page.records.isEmpty()) {
            builder.setMessage(page.reason.ifBlank { "No regions or connections were found on this page." })
        } else {
            val labels = page.records.map { "${it.label}\n${it.detail}" }.toTypedArray()
            builder.setItems(labels) { _, index ->
                val item = page.records[index]
                if (item.kind == "region" && item.id != page.regionId) openBrainMap(item.id) else showBrainMap(page)
            }
        }
        if (page.regionId != "root") builder.setNeutralButton("Overview") { _, _ -> openBrainMap() }
        page.nextCursor?.let { cursor -> builder.setPositiveButton("More") { _, _ ->
            openBrainMap(page.regionId.takeUnless { it == "root" }, cursor)
        } }
        mapDialog = builder.show()
    }

    private fun resetInstanceControls() {
        instanceDialog?.dismiss()
        instanceDialog = null
        checkingInstance = false
        evolutionRequestId++
        agentRequestId++
        brainSettingsRequestId++
        galleryEpoch++
        pendingGallerySave?.file?.delete()
        pendingGallerySave = null
    }

    private fun inspectInstance(state: MobileInstanceState? = null) {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        val operation = state?.operation
        if (checkingInstance || operation != null && (chatActive || learningActive)) return
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val current = gateway.instanceState(brainId, operation, state?.revision)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (operation == null) showInstanceState(current)
                    else setStatus(current.status ?: "Brain ${current.phase}.")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingInstance = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showInstanceState(state: MobileInstanceState) {
        val body = listOfNotNull("Host state: ${state.phase}",
            state.minimumContextTokens?.let { "Minimum context: $it tokens" },
            state.status, if (state.canResume) "A saved reply is available to resume." else null) + state.reconnect
        val builder = android.app.AlertDialog.Builder(this).setTitle("Brain controls")
            .setMessage(body.joinToString("\n\n"))
            .setNegativeButton("Close", null)
            .setNeutralButton("More") { _, _ -> showAdditionalBrainControls() }
        if (!chatActive && !learningActive) when (state.operation) {
            "load" -> builder.setPositiveButton("Load") { _, _ -> inspectInstance(state) }
            "unload" -> builder.setPositiveButton("Unload…") { _, _ ->
                instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Unload this brain on Studio?")
                    .setMessage("The host waits for a safe boundary and keeps saved work.")
                    .setPositiveButton("Unload") { _, _ -> inspectInstance(state) }
                    .setNegativeButton("Cancel", null).show()
            }
        }
        instanceDialog = builder.show()
    }

    private fun canChangeRecoveryPoints(): Boolean =
        !chatActive && !learningActive && queuedMessages.isEmpty() && draftTaskFiles.isEmpty()

    private fun showAdditionalBrainControls() {
        val agentBrainId = selectedBrain?.id
        android.app.AlertDialog.Builder(this).setTitle("Brain controls")
            .setItems(arrayOf("RAM & context", "Recovery Points", "Training & Evolution", "Export backup…", "Pending tool reviews", "Accelerators", "Brain settings", "Agents & native forks", "Generated media", "Plugins and tool permissions")) { _, selection ->
                when (selection) {
                    0 -> openResourceSettings()
                    1 -> openRecoveryPoints()
                    2 -> selectedBrain?.id?.let { openEvolution(it) }
                    3 -> chooseBackupExport()
                    4 -> openOutstandingToolReview()
                    5 -> openAccelerators()
                    6 -> openBrainSettings()
                    7 -> agentBrainId?.let { openAgentStatus(it) }
                    8 -> openGeneratedGallery()
                    9 -> openAccessControls()
                }
            }.setNegativeButton("Close", null).show()
    }

    private fun openAgentStatus(brainId: String, intent: MobileAgentIntent? = null) {
        val gateway = client ?: return
        if (selectedBrain?.id != brainId || selectedBrain?.readiness != "ready" || checkingInstance) return
        val requestId = ++agentRequestId
        checkingInstance = true
        updateActivityControls()
        if (intent is MobileAgentIntent.CreateFork) setStatus("Saving the native fork on Studio…")
        executor.execute {
            var receipt: String? = null
            try {
                receipt = intent?.let { gateway.controlAgent(brainId, it) }
                val saved = gateway.agentStatus(brainId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != agentRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    receipt?.let { setStatus(it) }
                    showAgentStatus(saved)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != agentRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(receipt?.let { "$it Could not refresh the list." } ?: friendlyError(error))
                    if (intent != null && receipt == null) {
                        val builder = AlertDialog.Builder(this).setTitle("Agent request not confirmed")
                            .setMessage(friendlyError(error))
                            .setNegativeButton("Close", null)
                            .setNeutralButton("Refresh status") { _, _ -> openAgentStatus(brainId) }
                        if (intent !is MobileAgentIntent.CreateFork && intent !is MobileAgentIntent.ConfirmMerge && intent !is MobileAgentIntent.StopMerge)
                            builder.setPositiveButton("Retry same request") { _, _ -> openAgentStatus(brainId, intent) }
                        instanceDialog = builder.show()
                    }
                }
            }
        }
    }

    private fun showAgentStatus(saved: MobileAgentStatus) {
        val rows = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(10), dp(24), dp(4))
        }
        fun line(value: String, heading: Boolean = false) {
            rows.addView(TextView(this).apply {
                text = value
                setPadding(0, dp(if (heading) 14 else 4), 0, dp(3))
                if (heading) setTypeface(typeface, Typeface.BOLD)
            })
        }
        fun action(label: String, onClick: () -> Unit) {
            rows.addView(Button(this).apply {
                text = label
                setOnClickListener {
                    if (selectedBrain?.id == saved.brainId) {
                        instanceDialog?.dismiss()
                        onClick()
                    }
                }
            })
        }
        line("Queue a task on a native fork or review a separate learned-state merge. Helper starts and tool approvals stay in Studio.")
        line("Native forks", true)
        saved.forkReview?.let { review ->
            action("Review & create fork") { editForkName(saved.brainId, review) }
        }
        if (saved.native.isEmpty()) line("No native forks for this brain.")
        for (fork in saved.native) {
            line("${fork.name} · ${fork.state}")
            if (saved.canMessage) action("Queue task on ${fork.name}") { editNativeMessage(saved.brainId, fork) }
            if (saved.canReviewMerge && saved.jobs.none { it.childId == fork.id && it.kind == "merge" &&
                    it.state in listOf("queued", "previewing", "applying", "interrupted") }) {
                action("Review merge for ${fork.name}") { reviewAgentMerge(saved.brainId, fork.id) }
            }
        }
        if (!saved.canMessage && saved.native.isNotEmpty()) line("Fork tasks are disabled for this brain on Studio.")
        val names = saved.native.associate { it.id to it.name }
        line("Recent native jobs", true)
        if (saved.jobs.isEmpty()) line("No saved native jobs.")
        for (job in saved.jobs) {
            val child = names[job.childId] ?: job.childId
            val shortId = job.id.take(8)
            line("${job.label} · $child · ${job.state}\n${job.updatedAt} · $shortId")
            if (job.canStop) action(if (job.kind == "merge") "Stop merge $shortId" else "Stop task $shortId") {
                if (job.kind == "merge")
                    confirmAgentAction(saved.brainId, "Stop this merge?", "Stop the merge from “$child” on Studio before apply?",
                        MobileAgentIntent.StopMerge(job.id))
                else confirmAgentAction(saved.brainId, "Stop this task?", "Stop task $shortId on “$child” in Studio?",
                    MobileAgentIntent.StopMessage(job.id))
            }
        }
        line("Recent external helpers", true)
        if (saved.helpers.isEmpty()) line("No saved helpers.")
        for (helper in saved.helpers) {
            line("${helper.label} · ${helper.state}\n${helper.updatedAt}")
            if (helper.canStop) action("Stop ${helper.label}") {
                confirmAgentAction(saved.brainId, "Stop this helper?", "Stop ${helper.label} on Studio?",
                    MobileAgentIntent.StopHelper(helper.id))
            }
        }
        instanceDialog = AlertDialog.Builder(this).setTitle("Agents & native forks").setView(ScrollView(this).apply { addView(rows) })
            .setNegativeButton("Close", null).setNeutralButton("Refresh") { _, _ -> openAgentStatus(saved.brainId) }.show()
    }

    private fun reviewAgentMerge(brainId: String, childId: String) {
        val gateway = client ?: return
        if (selectedBrain?.id != brainId || checkingInstance) return
        val requestId = ++agentRequestId
        checkingInstance = true
        updateActivityControls()
        setStatus("Preparing the exact merge review on Studio…")
        executor.execute {
            try {
                val review = gateway.reviewAgentMerge(brainId, childId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != agentRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (review.canApply) confirmAgentAction(brainId, "Queue learned-state merge?",
                        "Merge from “${review.sourceName}” into “${review.targetName}” on Studio?\n\n${review.scope}\n" +
                            "The fork is kept and weights are not averaged. Stop is unavailable once applying begins.",
                        MobileAgentIntent.ConfirmMerge(review.id, review.childId))
                    else setStatus(if (review.conflicts > 0L) "Studio found merge conflicts. Review them on Studio; no merge was queued."
                        else "Studio found no transferable learned state. No merge was queued.")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != agentRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun editForkName(brainId: String, review: MobileNativeForkReview, draft: String = "") {
        val input = EditText(this).apply { hint = "Native fork name"; isSingleLine = true; setText(draft) }
        val dialog = AlertDialog.Builder(this).setTitle("Name the saved fork").setView(input)
            .setNegativeButton("Cancel") { _, _ -> openAgentStatus(brainId) }
            .setPositiveButton("Review", null).show()
        instanceDialog = dialog
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val name = input.text.toString().trim()
            if (name.isBlank() || name.length > 120 || name.any { it.code < 32 || it.code == 127 }) {
                input.error = "Enter a fork name of up to 120 characters."
                return@setOnClickListener
            }
            if (selectedBrain?.id != brainId) return@setOnClickListener
            val source = selectedBrain?.name ?: brainId
            dialog.dismiss()
            confirmAgentAction(brainId, "Create saved fork?", "Create “$name” from “$source” on Studio? The new fork will not load or start a task.",
                MobileAgentIntent.CreateFork(review.id, name)) {
                if (selectedBrain?.id == brainId) editForkName(brainId, review, name)
            }
        }
    }

    private fun editNativeMessage(brainId: String, fork: MobileNativeFork, previous: MobileAgentIntent.Message? = null) {
        val input = EditText(this).apply { hint = "Fork task instructions"; minLines = 3; gravity = Gravity.TOP; setText(previous?.text.orEmpty()) }
        val dialog = AlertDialog.Builder(this).setTitle("Task on ${fork.name}").setView(input)
            .setNegativeButton("Cancel") { _, _ -> openAgentStatus(brainId) }.setPositiveButton("Review", null).show()
        instanceDialog = dialog
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val text = input.text.toString().trim()
            if (text.isEmpty() || '\u0000' in text || text.encodeToByteArray().size > 4096) {
                input.error = "Enter nonempty task instructions of up to 4096 UTF-8 bytes."
                return@setOnClickListener
            }
            dialog.dismiss()
            val intent = MobileAgentIntent.Message(fork.id, previous?.takeIf { it.text == text }?.requestId ?: UUID.randomUUID().toString(), text)
            confirmAgentAction(brainId, "Queue fork task?", "Queue a task on “${fork.name}” in Studio? It can load the fork when resources are ready. No merge starts.\n\n$text", intent) {
                if (selectedBrain?.id == brainId) editNativeMessage(brainId, fork, intent)
            }
        }
    }

    private fun confirmAgentAction(brainId: String, title: String, detail: String, intent: MobileAgentIntent,
        onCancel: () -> Unit = { openAgentStatus(brainId) }) {
        val label = when (intent) {
            is MobileAgentIntent.CreateFork -> "Create saved fork"
            is MobileAgentIntent.Message -> "Queue task"
            is MobileAgentIntent.ConfirmMerge -> "Queue merge"
            else -> "Stop"
        }
        instanceDialog = AlertDialog.Builder(this).setTitle(title).setMessage(detail)
            .setNegativeButton("Cancel") { _, _ -> onCancel() }
            .setPositiveButton(label) { _, _ -> openAgentStatus(brainId, intent) }.show()
    }

    private fun openEvolution(brainId: String, intent: MobileEvolutionIntent? = null) {
        val gateway = client ?: return
        if (selectedBrain?.id != brainId || selectedBrain?.readiness != "ready" || checkingInstance) return
        val stop = (intent as? MobileEvolutionIntent.Control)?.action == MobileEvolutionAction.STOP
        if (intent != null && !stop && (chatActive || learningActive || queuedMessages.isNotEmpty())) return
        val requestId = ++evolutionRequestId
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val status = intent?.let { gateway.evolveOnHost(brainId, it) }
                val runs = gateway.evolutionRuns(brainId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != evolutionRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    status?.let { setStatus(it) }
                    showEvolutionRuns(brainId, runs)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != evolutionRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun showEvolutionRuns(brainId: String, runs: List<MobileEvolutionRun>) {
        val entries = listOf("Start an isolated run…") + runs.map { "${it.title} · ${it.stateLabel}\n${it.createdAt} · ${it.runId.take(8)}" }
        instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Training & Evolution")
            .setItems(entries.toTypedArray()) { _, index ->
                if (index == 0) chooseEvolutionMode(brainId) else reviewEvolutionRun(brainId, runs[index - 1])
            }.setNeutralButton("Refresh") { _, _ -> openEvolution(brainId) }.setNegativeButton("Close", null).show()
    }

    private fun chooseEvolutionMode(brainId: String) {
        if (chatActive || learningActive || queuedMessages.isNotEmpty()) {
            setStatus("Finish this brain’s current work before starting Evolution.")
            return
        }
        val modes = MobileEvolutionMode.entries
        instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Start an isolated run")
            .setItems(modes.map { it.label }.toTypedArray()) { _, index ->
                val mode = modes[index]
                if (mode == MobileEvolutionMode.NAP) confirmEvolution(brainId, MobileEvolutionIntent.Start(mode))
                else editEvolutionInput(brainId, mode)
            }.setNegativeButton("Cancel", null).show()
    }

    private fun editEvolutionInput(brainId: String, mode: MobileEvolutionMode) {
        val objective = EditText(this).apply { hint = "Objective"; isSingleLine = true }
        val example = EditText(this).apply { hint = "Training text"; minLines = 3; gravity = Gravity.TOP }
        val fields = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(objective)
            if (mode == MobileEvolutionMode.TRAIN) addView(example)
        }
        val dialog = android.app.AlertDialog.Builder(this).setTitle(mode.label).setView(fields)
            .setNegativeButton("Cancel", null).setPositiveButton("Review", null).show()
        instanceDialog = dialog
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val goal = objective.text.toString().trim()
            val text = example.text.toString().trim()
            if (goal.isEmpty() || goal.encodeToByteArray().size > 512) { objective.error = "Enter up to 512 bytes."; return@setOnClickListener }
            if (mode == MobileEvolutionMode.TRAIN && (text.isEmpty() || text.encodeToByteArray().size > 16_384)) {
                example.error = "Enter up to 16 KiB of text."; return@setOnClickListener
            }
            dialog.dismiss()
            confirmEvolution(brainId, MobileEvolutionIntent.Start(mode, goal, text))
        }
    }

    private fun reviewEvolutionRun(brainId: String, run: MobileEvolutionRun) {
        val info = "${run.stateLabel} · ${run.runId.take(8)}" + when (run.evaluationPassed) {
            true -> "\nProtected evaluation passed."
            false -> "\nProtected evaluation did not pass."
            null -> ""
        }
        val builder = android.app.AlertDialog.Builder(this).setTitle("${run.title} run").setNegativeButton("Close", null)
        if (run.actions.isEmpty()) builder.setMessage(info)
        else builder.setItems((listOf(info) + run.actions.map { it.label }).toTypedArray()) { _, index ->
            if (index > 0) confirmEvolution(brainId, MobileEvolutionIntent.Control(run.actions[index - 1], run))
        }
        instanceDialog = builder.setNeutralButton("Saved runs") { _, _ -> openEvolution(brainId) }.show()
    }

    private fun confirmEvolution(brainId: String, intent: MobileEvolutionIntent) {
        val (label, details) = when (intent) {
            is MobileEvolutionIntent.Start -> "Start ${intent.mode.label} on Studio" to
                if (intent.mode == MobileEvolutionMode.NAP) "Run Nap using the current brain and previously registered evaluation data. Nothing is installed by this step."
                else "${intent.mode.label} for “${intent.objective}” in an isolated candidate. Nothing is installed by this step."
            is MobileEvolutionIntent.Control -> {
                val target = "${intent.run.title} run ${intent.run.runId.take(8)}."
                intent.action.label to when (intent.action) {
                    MobileEvolutionAction.STOP -> "Stop the exact $target"
                    MobileEvolutionAction.INSTALL -> "Apply the exact candidate from $target Studio requires protected evaluation to pass before installation."
                    MobileEvolutionAction.ROLLBACK -> "Restore the verified state before installation of $target"
                }
            }
        }
        instanceDialog = android.app.AlertDialog.Builder(this).setTitle(label).setMessage(details)
            .setNegativeButton("Cancel", null).setPositiveButton("Confirm") { _, _ -> openEvolution(brainId, intent) }.show()
    }

    private fun showBuildOnHost() {
        val gateway = client ?: return
        if (buildingOnHost || copyingBackup || chatActive || learningActive) return
        val ids = listOf("mini", "basic", "standard", "ultra")
        val presets = listOf("0.10", "0.30", "0.55")
        val layout = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(24, 8, 24, 8)
        }
        val name = EditText(this).apply { hint = "Brain name"; isSingleLine = true }
        val architecture = Spinner(this).apply {
            contentDescription = "Architecture"
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item,
                listOf("Mini · LittleBit", "Basic · plain ternary", "Standard · adaptive connections", "Ultra · expanded neural architecture"))
            setSelection(3)
        }
        val bpw = Spinner(this).apply {
            visibility = View.GONE
            contentDescription = "Mini bits per weight"
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, presets.map { "$it BPW" })
            setSelection(1)
        }
        architecture.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                bpw.visibility = if (position == 0) View.VISIBLE else View.GONE
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
        }
        val personalized = android.widget.Switch(this).apply { text = "Personalized"; isChecked = true }
        layout.addView(name); layout.addView(architecture); layout.addView(bpw); layout.addView(personalized)
        layout.addView(TextView(this).apply {
            text = "Studio sizes and builds the brain on its host with its starter material and enabled personalization."
        })
        val materialLabel = TextView(this)
        buildMaterialLabel = materialLabel
        layout.addView(materialLabel)
        layout.addView(Button(this).apply {
            text = "Add Build files"
            setOnClickListener { chooseBuildFiles() }
        })
        layout.addView(Button(this).apply {
            text = "Remove a Build file"
            setOnClickListener { chooseBuildFileToRemove() }
        })
        refreshBuildMaterialLabel()
        val dialog = android.app.AlertDialog.Builder(this).setTitle("New brain").setView(layout)
            .setNegativeButton("Cancel", null).setPositiveButton("Build on Studio", null).show()
        dialog.setOnDismissListener { if (buildMaterialLabel === materialLabel) buildMaterialLabel = null }
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val cleaned = name.text.toString().trim()
            if (cleaned.isEmpty() || cleaned.length > 120) { name.error = "Enter a valid brain name."; return@setOnClickListener }
            if (preparingBuildFiles) return@setOnClickListener
            val type = ids.getOrNull(architecture.selectedItemPosition) ?: return@setOnClickListener
            val packing = if (type == "mini") presets.getOrNull(bpw.selectedItemPosition) else null
            dialog.dismiss()
            buildOnHost(gateway, cleaned, type, packing, personalized.isChecked)
        }
        if (!preparingBuildFiles) {
            preparingBuildFiles = true
            refreshBuildMaterialLabel()
            executor.execute {
                try {
                    val selections = gateway.listBuildMaterials()
                    main.post {
                        if (client !== gateway) return@post
                        buildMaterials.clear()
                        buildMaterials.addAll(selections)
                        preparingBuildFiles = false
                        refreshBuildMaterialLabel()
                    }
                } catch (error: Exception) {
                    main.post {
                        if (client !== gateway) return@post
                        preparingBuildFiles = false
                        refreshBuildMaterialLabel()
                        android.widget.Toast.makeText(this, friendlyError(error), android.widget.Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
    }

    private fun showMergeOnHost() {
        val gateway = client ?: return
        val candidates = brains.filter { it.readiness == "ready" && it.architectureChoice != null }
        if (mergingOnHost || candidates.size < 2) { openMergeOperations(); return }
        if (buildingOnHost || copyingBackup || chatActive || learningActive) return
        val selected = linkedSetOf<Int>()
        val dialog = android.app.AlertDialog.Builder(this).setTitle("Parents · same architecture")
            .setMultiChoiceItems(candidates.map { it.displayName }.toTypedArray(), null) { view, index, checked ->
                if (checked) {
                    val family = selected.firstOrNull()?.let { candidates[it].architectureChoice }
                    if (family != null && candidates[index].architectureChoice != family) {
                        (view as android.app.AlertDialog).listView.setItemChecked(index, false)
                        android.widget.Toast.makeText(this, "Choose parents of the same architecture.", android.widget.Toast.LENGTH_SHORT).show()
                    } else selected.add(index)
                } else selected.remove(index)
            }
            .setNegativeButton("Cancel", null).setNeutralButton("Saved merges") { _, _ -> openMergeOperations() }
            .setPositiveButton("Review Merge", null).show()
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            if (selected.size < 2) {
                android.widget.Toast.makeText(this, "Select at least two parents.", android.widget.Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            val chosen = selected.sorted().map { candidates[it] }
            dialog.dismiss()
            val name = EditText(this).apply { hint = "Merged brain name"; isSingleLine = true }
            val confirm = android.app.AlertDialog.Builder(this).setTitle("Merge ${chosen.size} parents on Studio?")
                .setMessage("Studio preserves the original brains. Credentials and active grants aren’t copied.")
                .setView(name).setNegativeButton("Cancel", null).setPositiveButton("Merge on Studio", null).show()
            confirm.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val cleaned = name.text.toString().trim()
                if (cleaned.isEmpty() || cleaned.length > 120) { name.error = "Enter a valid name."; return@setOnClickListener }
                confirm.dismiss()
                mergeOnHost(gateway, cleaned, chosen.map { it.id })
            }
        }
    }

    private fun openMergeOperations(operationId: String? = null, command: String? = null) {
        val gateway = client ?: return
        if (checkingMergeOperations) return
        checkingMergeOperations = true
        executor.execute {
            try {
                val result = if (operationId != null && command != null) gateway.controlMerge(operationId, command) else null
                val entries = gateway.mergeOperations()
                main.post {
                    if (client !== gateway) return@post
                    checkingMergeOperations = false
                    if (result?.state == "complete") loadBrains(gateway, false)
                    showMergeOperations(entries)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway) return@post
                    checkingMergeOperations = false
                    showChatPanel()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun showMergeOperations(entries: List<MobileMergeOperation>) {
        val builder = android.app.AlertDialog.Builder(this).setTitle("Saved Merge operations")
            .setPositiveButton("Refresh") { _, _ -> openMergeOperations() }.setNegativeButton("Close", null)
        if (entries.isEmpty()) builder.setMessage("No saved Merge operations.")
        else builder.setItems(entries.map { "${it.name}\n${it.state} · ${it.filesCopied}/${it.filesDiscovered} files" }.toTypedArray()) { _, index ->
            val item = entries[index]
            val detail = android.app.AlertDialog.Builder(this).setTitle(item.name)
                .setMessage(item.error ?: "Merge ${item.state} on Studio.").setNegativeButton("Close", null)
            if (item.running || item.state == "paused") {
                detail.setPositiveButton(if (item.running) "Pause" else "Resume") { _, _ ->
                    openMergeOperations(item.operationId, if (item.running) "pause" else "resume")
                }
                detail.setNeutralButton("Stop…") { _, _ ->
                    android.app.AlertDialog.Builder(this).setTitle("Stop this incomplete merge?")
                        .setMessage("Studio keeps all parent brains.")
                        .setNegativeButton("Cancel", null)
                        .setPositiveButton("Stop merge") { _, _ -> openMergeOperations(item.operationId, "cancel") }.show()
                }
            }
            detail.show()
        }
        builder.show()
    }

    private fun mergeOnHost(gateway: OmniGatewayClient, name: String, parentIds: List<String>) {
        if (client !== gateway || buildingOnHost || mergingOnHost || copyingBackup || chatActive || learningActive) return
        mergingOnHost = true
        showChatPanel()
        setStatus("Studio is merging the selected brains…")
        updateActivityControls()
        executor.execute {
            try {
                val result = gateway.mergeOnHost(name, parentIds)
                main.post {
                    if (client !== gateway) return@post
                    mergingOnHost = false
                    if (result.state == "complete") loadBrains(gateway, false)
                    setStatus(if (result.state == "complete") "$name is ready on Studio."
                        else result.error ?: "Merge ${result.state} on Studio. Check the saved operation before retrying.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway) return@post
                    mergingOnHost = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun buildOnHost(gateway: OmniGatewayClient, name: String, architecture: String, bpw: String?, personalized: Boolean) {
        if (client !== gateway || buildingOnHost || preparingBuildFiles || copyingBackup || chatActive || learningActive) return
        val selections = buildMaterials.map { it.id }
        buildingOnHost = true
        showChatPanel()
        setStatus("Studio is building the brain…")
        updateActivityControls()
        executor.execute {
            try {
                val ready = gateway.buildOnHost(name, architecture, bpw, personalized, selections)
                main.post {
                    if (client !== gateway) return@post
                    buildingOnHost = false
                    buildMaterials.removeAll { it.id in selections }
                    loadBrains(gateway, false)
                    setStatus("$ready is ready on Studio.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway) return@post
                    buildingOnHost = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun refreshBuildMaterialLabel() {
        buildMaterialLabel?.text = if (preparingBuildFiles) "Preparing Build files…"
            else if (buildMaterials.isEmpty()) "No additional learning files selected."
            else buildMaterials.joinToString("\n") { it.name }
    }

    private fun chooseBuildFiles() {
        if (client == null || preparingBuildFiles || buildingOnHost) return
        val picker = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        }
        startActivityForResult(picker, BUILD_FILES_REQUEST)
    }

    private fun stageBuildFiles(uris: List<Uri>) {
        val gateway = client ?: return
        if (uris.isEmpty() || preparingBuildFiles || buildingOnHost) return
        preparingBuildFiles = true
        refreshBuildMaterialLabel()
        updateActivityControls()
        executor.execute {
            var error: Exception? = null
            try {
                for (uri in uris) {
                    val metadata = fileMetadata(uri)
                    val input = contentResolver.openInputStream(uri) ?: throw IOException("Android could not open this Build file.")
                    val selected = input.use { gateway.stageBuildMaterial(metadata.name, metadata.bytes, it) }
                    main.post { if (client === gateway) buildMaterials.add(selected) }
                }
            } catch (failure: Exception) { error = failure }
            main.post {
                if (client !== gateway) return@post
                preparingBuildFiles = false
                refreshBuildMaterialLabel()
                if (error != null) android.widget.Toast.makeText(this, error?.let { friendlyError(it) }, android.widget.Toast.LENGTH_LONG).show()
                updateActivityControls()
            }
        }
    }

    private fun chooseBuildFileToRemove() {
        val gateway = client ?: return
        if (preparingBuildFiles || buildingOnHost || buildMaterials.isEmpty()) return
        val items = buildMaterials.toList()
        android.app.AlertDialog.Builder(this).setTitle("Remove a staged Build file")
            .setItems(items.map { it.name }.toTypedArray()) { _, index ->
                val selected = items[index]
                if (preparingBuildFiles || buildingOnHost || client !== gateway) return@setItems
                preparingBuildFiles = true
                refreshBuildMaterialLabel()
                executor.execute {
                    try {
                        gateway.removeBuildMaterial(selected.id)
                        main.post {
                            if (client !== gateway) return@post
                            buildMaterials.removeAll { it.id == selected.id }
                            preparingBuildFiles = false
                            refreshBuildMaterialLabel()
                        }
                    } catch (error: Exception) {
                        main.post {
                            if (client !== gateway) return@post
                            preparingBuildFiles = false
                            refreshBuildMaterialLabel()
                            android.widget.Toast.makeText(this, friendlyError(error), android.widget.Toast.LENGTH_LONG).show()
                        }
                    }
                }
            }.setNegativeButton("Close", null).show()
    }

    private fun openResourceSettings(reviewed: MobileResourceSettings? = null, mode: String? = null,
        percent: Int? = null, context: Long? = null) {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (checkingInstance) return
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val saved = gateway.resourceSettings(brainId, reviewed, mode, percent, context)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (reviewed == null) showResourceSettings(saved) else setStatus("Resource settings saved on Studio.")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingInstance = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showResourceSettings(saved: MobileResourceSettings) {
        val body = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(24, 8, 24, 8)
        }
        val automatic = android.widget.Switch(this).apply { text = "Automatic RAM"; isChecked = saved.mode == "auto" }
        val share = EditText(this).apply {
            hint = "Share of safe RAM (30–100%)"
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(saved.percent.coerceAtLeast(30).toString())
            visibility = if (automatic.isChecked) View.GONE else View.VISIBLE
        }
        automatic.setOnCheckedChangeListener { _, enabled -> share.visibility = if (enabled) View.GONE else View.VISIBLE }
        val context = EditText(this).apply {
            hint = "Active context tokens"
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(saved.contextTokens.toString())
        }
        body.addView(automatic); body.addView(share); body.addView(context)
        body.addView(TextView(this).apply { text = "Current minimum: ${saved.minimumContextTokens} tokens" })
        val dialog = android.app.AlertDialog.Builder(this).setTitle("RAM & context").setView(body)
            .setNegativeButton("Cancel", null).setPositiveButton("Apply on Studio", null).show()
        instanceDialog = dialog
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val ram = if (automatic.isChecked) 0 else share.text.toString().toIntOrNull()
            val tokens = context.text.toString().toLongOrNull()
            if (ram == null || !automatic.isChecked && ram !in 30..100) { share.error = "Choose 30–100%."; return@setOnClickListener }
            if (tokens == null || tokens < saved.minimumContextTokens) {
                context.error = "Enter at least ${saved.minimumContextTokens} tokens."
                return@setOnClickListener
            }
            dialog.dismiss()
            openResourceSettings(saved, if (automatic.isChecked) "auto" else "manual", ram, tokens)
        }
    }

    private fun openAccessControls() {
        val gateway = client ?: return
        val brain = selectedBrain?.takeIf { it.readiness == "ready" } ?: return
        accessControls.open(gateway, brain.id,
            current = { client === gateway && selectedBrain?.id == brain.id && !isFinishing && !isDestroyed },
            writable = { !chatActive && !learningActive })
    }

    private fun openBrainSettings(gateway: OmniGatewayClient? = client, brainId: String? = selectedBrain?.id,
        reviewed: MobileBrainSettings? = null, change: MobileBrainSettingChange? = null) {
        if (gateway == null || brainId == null || client !== gateway || selectedBrain?.id != brainId ||
            selectedBrain?.readiness != "ready" || checkingInstance || change != null && (chatActive || learningActive)) return
        val requestId = ++brainSettingsRequestId
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val saved = gateway.brainSettings(brainId, reviewed, change)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != brainSettingsRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (change != null) setStatus("Brain setting saved on Studio.")
                    showBrainSettings(gateway, saved, requestId)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != brainSettingsRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun showBrainSettings(gateway: OmniGatewayClient, saved: MobileBrainSettings, requestId: Long) {
        val toggles = MobileBrainToggle.entries
        val entries = toggles.map { "${it.label} · ${if (it.read(saved)) "On" else "Off"}" } +
            "Extra Best Work candidates · ${saved.bestWorkExplorationBranches}"
        fun stillCurrent() = client === gateway && selectedBrain?.id == saved.brainId && requestId == brainSettingsRequestId
        fun confirm(change: MobileBrainSettingChange, summary: String) {
            if (!stillCurrent()) return
            val label = selectedBrain?.name ?: "the selected brain"
            instanceDialog = AlertDialog.Builder(this).setTitle("Apply brain setting on Studio?")
                .setMessage("$summary for $label.")
                .setNegativeButton("Cancel", null).setPositiveButton("Apply change") { _, _ ->
                    if (stillCurrent()) openBrainSettings(gateway, saved.brainId, saved, change)
                }.show()
        }
        instanceDialog = AlertDialog.Builder(this).setTitle("Brain settings")
            .setItems(entries.toTypedArray()) { _, index ->
                if (!stillCurrent()) return@setItems
                if (index < toggles.size) {
                    val option = toggles[index]
                    val enabled = !option.read(saved)
                    confirm(MobileBrainSettingChange.Toggle(option, enabled), "${if (enabled) "Enable" else "Disable"} ${option.label}")
                } else {
                    val counts = (1..16).map(Int::toString).toTypedArray()
                    instanceDialog = AlertDialog.Builder(this).setTitle("Extra Best Work candidates")
                        .setSingleChoiceItems(counts, saved.bestWorkExplorationBranches - 1) { dialog, selection ->
                            dialog.dismiss()
                            val count = selection + 1
                            if (count != saved.bestWorkExplorationBranches)
                                confirm(MobileBrainSettingChange.Candidates(count), "Set extra Best Work candidates to $count")
                            else if (stillCurrent()) showBrainSettings(gateway, saved, requestId)
                        }.setNegativeButton("Cancel", null).show()
                }
            }.setNeutralButton("Refresh") { _, _ -> if (stillCurrent()) openBrainSettings(gateway, saved.brainId) }
            .setNegativeButton("Close", null).show()
    }

    private fun ownsGallery(owner: GalleryOwner): Boolean = client === owner.gateway && selectedBrain?.id == owner.brainId &&
        galleryEpoch == owner.epoch && !isFinishing && !isDestroyed

    private fun openGeneratedGallery(previous: GalleryOwner? = null, cursor: String? = null) {
        val gateway = client ?: return
        val brain = selectedBrain?.takeIf { it.readiness == "ready" } ?: return
        if (checkingInstance || previous != null && !ownsGallery(previous)) return
        val owner = GalleryOwner(gateway, brain.id, ++galleryEpoch)
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val page = gateway.generatedMedia(brain.id, cursor)
                main.post {
                    if (!ownsGallery(owner)) return@post
                    checkingInstance = false
                    updateActivityControls()
                    showGeneratedGallery(owner, page)
                }
            } catch (error: Exception) {
                main.post {
                    if (!ownsGallery(owner)) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun showGeneratedGallery(owner: GalleryOwner, page: MobileGeneratedMediaPage) {
        val builder = AlertDialog.Builder(this).setTitle("Generated media").setNegativeButton("Close", null)
            .setNeutralButton("Refresh") { _, _ -> openGeneratedGallery(owner) }
        page.nextCursor?.let { cursor -> builder.setPositiveButton("Next page") { _, _ -> openGeneratedGallery(owner, cursor) } }
        if (page.artifacts.isEmpty()) builder.setMessage("No saved generated media on this page.")
        else builder.setItems(page.artifacts.map { artifact ->
            val size = android.text.format.Formatter.formatFileSize(this, artifact.bytes)
            val state = if (!artifact.available) " · Unavailable" else if (!artifact.canDownload) " · Open in Studio" else ""
            "${artifact.modality.replaceFirstChar { it.uppercase() }} · $size · ${artifact.createdAt}$state"
        }.toTypedArray()) { _, index ->
            if (!ownsGallery(owner)) return@setItems
            val artifact = page.artifacts[index]
            if (!artifact.canDownload) {
                setStatus(if (artifact.available) "Use Studio for files over 1 GiB." else "This file is unavailable on Studio.")
                showGeneratedGallery(owner, page)
            } else instanceDialog = AlertDialog.Builder(this).setTitle("Download this saved ${artifact.modality}?")
                .setMessage("Studio will send only the reviewed file.")
                .setNegativeButton("Cancel") { _, _ -> if (ownsGallery(owner)) showGeneratedGallery(owner, page) }
                .setNeutralButton("Save as…") { _, _ -> prepareGeneratedMedia(owner, artifact, true) }
                .setPositiveButton("Open") { _, _ -> prepareGeneratedMedia(owner, artifact, false) }.show()
        }
        instanceDialog = builder.show()
    }

    private fun prepareGeneratedMedia(owner: GalleryOwner, artifact: MobileGeneratedArtifact, save: Boolean) {
        if (!ownsGallery(owner) || checkingInstance) return
        checkingInstance = true
        updateActivityControls()
        setStatus("Verifying the reviewed file from Studio…")
        executor.execute {
            try {
                val directory = File(cacheDir, "generated-media")
                val expiry = System.currentTimeMillis() - 24 * 60 * 60 * 1000L
                directory.listFiles()?.filter { it.isFile && it.name.startsWith("omni-gallery-") && it.lastModified() < expiry }?.forEach { it.delete() }
                val file = owner.gateway.downloadGeneratedMedia(owner.brainId, artifact, directory)
                main.post {
                    if (!ownsGallery(owner)) { file.delete(); return@post }
                    checkingInstance = false
                    updateActivityControls()
                    try {
                        if (save) {
                            pendingGallerySave = PendingGallerySave(owner, file, artifact.bytes)
                            val picker = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                                addCategory(Intent.CATEGORY_OPENABLE)
                                type = artifact.mimeType
                                putExtra(Intent.EXTRA_TITLE, "Generated-${artifact.modality}.${artifact.suffix}")
                            }
                            startActivityForResult(picker, GENERATED_MEDIA_SAVE_REQUEST)
                        } else {
                            val uri = FileProvider.getUriForFile(this, "$packageName.capture", file)
                            startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(uri, artifact.mimeType).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
                            setStatus("Reviewed file opened.")
                        }
                    } catch (error: Exception) {
                        pendingGallerySave = null
                        file.delete()
                        setStatus(if (save) friendlyError(error) else "Android could not open this file type. Use Save as… to keep it.")
                    }
                }
            } catch (error: Exception) {
                main.post {
                    if (!ownsGallery(owner)) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun saveGeneratedMedia(uri: Uri, pending: PendingGallerySave) {
        val admitted = ownsGallery(pending.owner)
        executor.execute {
            var failure: String? = null
            try {
                if (!admitted || client !== pending.owner.gateway || pending.file.length() != pending.bytes)
                    throw IOException("The reviewed file or pairing is no longer current.")
                val copied = pending.file.inputStream().use { source ->
                    val target = contentResolver.openOutputStream(uri, "w") ?: throw IOException("Android could not open the save destination.")
                    target.use { source.copyTo(it, 256 * 1024) }
                }
                if (copied != pending.bytes) throw IOException("Android did not save the complete file.")
            } catch (error: Exception) {
                val removed = removeIncompleteBackup(uri)
                failure = friendlyError(error) + if (removed) "" else " Android may have left an incomplete document."
            } finally { pending.file.delete() }
            main.post { if (ownsGallery(pending.owner)) setStatus(failure ?: "Generated media saved.") }
        }
    }

    private fun openAccelerators(
        gateway: OmniGatewayClient? = client,
        brainId: String? = selectedBrain?.id,
        reviewed: MobileAcceleratorSettings? = null,
        allocation: MobileAcceleratorAllocation? = null,
    ) {
        if (gateway == null || brainId == null || client !== gateway || selectedBrain?.id != brainId ||
            selectedBrain?.readiness != "ready" || checkingInstance || allocation != null && (chatActive || learningActive)) return
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val current = gateway.acceleratorSettings(brainId, reviewed, allocation)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (allocation != null) setStatus("Accelerator allocation saved on Studio.")
                    showAccelerators(gateway, brainId, current)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showAccelerators(gateway: OmniGatewayClient, brainId: String, saved: MobileAcceleratorSettings) {
        val builder = AlertDialog.Builder(this).setTitle("Accelerators")
            .setNegativeButton("Close", null)
            .setNeutralButton("Refresh") { _, _ -> openAccelerators(gateway, brainId) }
        if (saved.devices.isEmpty()) builder.setMessage("Studio did not report any accelerators.")
        else builder.setItems(saved.devices.map { "${it.label} · ${it.backend}" }.toTypedArray()) { _, index ->
            if (client === gateway && selectedBrain?.id == brainId) showAcceleratorEditor(gateway, brainId, saved, saved.devices[index])
        }
        instanceDialog = builder.show()
    }

    private fun showAcceleratorEditor(gateway: OmniGatewayClient, brainId: String, saved: MobileAcceleratorSettings,
        device: MobileAcceleratorDevice) {
        val current = device.allocation
        val enabled = android.widget.Switch(this).apply { text = "Enabled"; isChecked = current.enabled }
        val automatic = android.widget.Switch(this).apply { text = "Automatic allocation"; isChecked = current.mode == "auto" }
        val increases = android.widget.Switch(this).apply { text = "Allow automatic increases"; isChecked = current.autoIncrease }
        val share = EditText(this).apply {
            hint = "Memory share (1–100%)"
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(if (current.percent == current.percent.toInt().toDouble()) current.percent.toInt().toString() else current.percent.toString())
        }
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
            addView(TextView(this@MainActivity).apply {
                text = listOfNotNull(device.kind.uppercase(), device.backend, "Unified memory".takeIf { device.unifiedMemory == true }).joinToString(" · ")
            })
            if (device.availableBytes != null && device.totalBytes != null) {
                addView(TextView(this@MainActivity).apply {
                    val available = android.text.format.Formatter.formatFileSize(this@MainActivity, device.availableBytes)
                    val total = android.text.format.Formatter.formatFileSize(this@MainActivity, device.totalBytes)
                    text = "$available available of $total"
                })
            }
            device.unavailableReason?.let { note -> addView(TextView(this@MainActivity).apply { text = note }) }
            addView(enabled); addView(automatic); addView(share)
            if (saved.allowAutomaticIncrease) addView(increases)
        }
        val dialog = AlertDialog.Builder(this).setTitle(device.label).setView(ScrollView(this).apply { addView(body) })
            .setNegativeButton("Cancel", null).setPositiveButton("Review change", null).show()
        instanceDialog = dialog
        val review = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
        review.isEnabled = !chatActive && !learningActive
        review.setOnClickListener {
            val percent = share.text.toString().toIntOrNull()
            if (percent == null || percent !in 1..100) {
                share.error = "Choose a whole-number share from 1 to 100%."
                return@setOnClickListener
            }
            val draft = current.copy(enabled = enabled.isChecked, mode = if (automatic.isChecked) "auto" else "manual",
                percent = percent.toDouble(), autoIncrease = saved.allowAutomaticIncrease && increases.isChecked)
            val details = "${device.label} · ${if (draft.enabled) "Enabled" else "Disabled"} · ${draft.mode} $percent%" +
                " · Automatic increases ${if (draft.autoIncrease) "on" else "off"}"
            dialog.dismiss()
            instanceDialog = AlertDialog.Builder(this).setTitle("Apply accelerator allocation on Studio?")
                .setMessage(details).setNegativeButton("Cancel", null)
                .setPositiveButton("Apply on Studio") { _, _ -> openAccelerators(gateway, brainId, saved, draft) }.show()
        }
    }

    private fun chooseBackupExport() {
        val gateway = client ?: return
        val brain = selectedBrain?.takeIf { it.readiness == "ready" } ?: return
        if (copyingBackup || chatActive || learningActive) return
        val modes = MobileBackupMode.entries
        android.app.AlertDialog.Builder(this).setTitle("Export private saved content?")
            .setItems(modes.map { it.label }.toTypedArray()) { _, option ->
                if (client !== gateway || selectedBrain?.id != brain.id || copyingBackup || chatActive || learningActive) return@setItems
                pendingBackup = PendingBackup(gateway, brain.id, modes[option])
                val name = brain.name.replace(Regex("[^A-Za-z0-9._ -]"), "_").trim().take(80).ifBlank { "Backup" }
                val picker = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "application/octet-stream"
                    putExtra(Intent.EXTRA_TITLE, "$name.omni")
                }
                startActivityForResult(picker, EXPORT_BACKUP_REQUEST)
            }
            .setNegativeButton("Cancel", null).show()
    }

    private fun saveBackup(uri: Uri, pending: PendingBackup) {
        if (client !== pending.gateway || selectedBrain?.id != pending.brainId || copyingBackup || chatActive || learningActive) {
            executor.execute { removeIncompleteBackup(uri) }
            return
        }
        copyingBackup = true
        setStatus("Preparing private backup on Studio…")
        updateActivityControls()
        executor.execute {
            try {
                saveVerifiedMobileBackup(cacheDir, { staged -> pending.gateway.exportBackup(pending.brainId, pending.mode, staged) }, {
                    if (client !== pending.gateway) throw IOException("The pairing ended before the backup could be saved.")
                    contentResolver.openOutputStream(uri, "w") ?: throw IOException("Android could not open the backup destination.")
                })
                main.post {
                    if (client !== pending.gateway) return@post
                    copyingBackup = false
                    setStatus("Backup saved.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                val removed = removeIncompleteBackup(uri)
                main.post {
                    if (client !== pending.gateway) return@post
                    copyingBackup = false
                    val cleanup = if (removed) "" else " Android may have left an empty or incomplete document."
                    setStatus("Backup not confirmed: ${friendlyError(error)}$cleanup")
                    updateActivityControls()
                }
            }
        }
    }

    /** Only used with the new document returned by our ACTION_CREATE_DOCUMENT picker. */
    private fun removeIncompleteBackup(uri: Uri): Boolean = runCatching {
        DocumentsContract.isDocumentUri(this, uri) && DocumentsContract.deleteDocument(contentResolver, uri)
    }.getOrDefault(false)

    private fun chooseBackupImport() {
        if (client == null || copyingBackup || chatActive || learningActive) return
        val picker = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(picker, IMPORT_BACKUP_REQUEST)
    }

    private fun importBackup(uri: Uri) {
        val gateway = client ?: return
        if (copyingBackup || chatActive || learningActive) return
        val file = fileMetadata(uri)
        if (!file.name.endsWith(".omni", ignoreCase = true)) {
            setStatus("Select an .omni backup.")
            return
        }
        android.app.AlertDialog.Builder(this).setTitle("Import this backup on Studio?")
            .setMessage("${file.name}\n\nThe host will save it without automatically loading the brain.")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Import") { _, _ ->
                if (client !== gateway || copyingBackup || chatActive || learningActive) return@setPositiveButton
                copyingBackup = true
                showChatPanel()
                setStatus("Uploading the backup to Studio…")
                updateActivityControls()
                executor.execute {
                    try {
                        val input = contentResolver.openInputStream(uri) ?: throw IOException("Android could not open this backup.")
                        val name = input.use { gateway.importBackup(file.name, file.bytes, it) }
                        main.post {
                            if (client !== gateway) return@post
                            copyingBackup = false
                            loadBrains(gateway, false)
                            setStatus("Imported $name on Studio. It was not loaded automatically.")
                            updateActivityControls()
                        }
                    } catch (error: Exception) {
                        main.post {
                            if (client !== gateway) return@post
                            copyingBackup = false
                            setStatus(friendlyError(error))
                            updateActivityControls()
                        }
                    }
                }
            }.show()
    }

    private fun openRecoveryPoints(label: String? = null, restoring: MobileRecoveryPoint? = null, revision: Long? = null) {
        val gateway = client ?: return
        val brain = selectedBrain?.takeIf { it.readiness == "ready" } ?: return
        if (checkingInstance || (label != null || restoring != null) && !canChangeRecoveryPoints()) return
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                if (label != null) gateway.createRecoveryPoint(brain.id, label)
                if (restoring != null && revision != null) {
                    gateway.restoreRecoveryPoint(brain.id, restoring, revision)
                    main.post {
                        if (client !== gateway || selectedBrain?.id != brain.id) return@post
                        checkingInstance = false
                        setStatus("Recovery Point restored on Studio.")
                        updateActivityControls()
                        loadHistory(brain)
                    }
                } else {
                    val list = gateway.recoveryPoints(brain.id)
                    main.post {
                        if (client !== gateway || selectedBrain?.id != brain.id) return@post
                        checkingInstance = false
                        updateActivityControls()
                        showRecoveryPoints(list)
                    }
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brain.id) return@post
                    checkingInstance = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showRecoveryPoints(list: MobileRecoveryPoints) {
        val builder = android.app.AlertDialog.Builder(this).setTitle("Recovery Points").setNegativeButton("Close", null)
        if (list.points.isEmpty()) builder.setMessage("No Recovery Points yet.")
        else builder.setItems(list.points.map { "${it.label}\n${it.createdAt}" }.toTypedArray()) { _, index ->
            if (!canChangeRecoveryPoints()) return@setItems
            val point = list.points[index]
            instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Restore this Recovery Point on Studio?")
                .setMessage("${point.label}\n\nThis replaces the current saved state. The brain stays unloaded.")
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Restore") { _, _ -> openRecoveryPoints(restoring = point, revision = list.revision) }.show()
        }
        if (canChangeRecoveryPoints()) builder.setPositiveButton("Create…") { _, _ ->
            val input = EditText(this).apply { hint = "Label (optional)"; isSingleLine = true }
            instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Create Recovery Point").setView(input)
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Create") { _, _ -> openRecoveryPoints(label = input.text.toString()) }.show()
        }
        instanceDialog = builder.show()
    }

    private fun resetQuestions() {
        questionDialog?.dismiss()
        questionDialog = null
        checkingQuestions = false
    }

    private fun openQuestions() {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (checkingQuestions) return
        checkingQuestions = true
        updateActivityControls()
        executor.execute {
            try {
                val items = gateway.listQuestions(brainId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingQuestions = false
                    updateActivityControls()
                    if (items.isEmpty()) { setStatus("No unanswered questions."); return@post }
                    questionDialog = android.app.AlertDialog.Builder(this).setTitle("Questions")
                        .setItems(items.map { it.prompt }.toTypedArray()) { _, index -> showQuestion(gateway, brainId, items[index]) }
                        .setNegativeButton("Close", null).show()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingQuestions = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showQuestion(gateway: OmniGatewayClient, brainId: String, question: MobileQuestion, other: Boolean = false) {
        if (client !== gateway || selectedBrain?.id != brainId) return
        val builder = android.app.AlertDialog.Builder(this).setTitle(question.prompt)
            .setNegativeButton("Close", null).setPositiveButton("Send answer", null)
        val choosing = question.mode != "text" && !other
        val selected = linkedSetOf<Int>()
        val written = if (choosing) {
            val labels = question.options.map { listOfNotNull(it.label, it.description).joinToString("\n") }.toTypedArray()
            if (question.mode == "single") {
                builder.setSingleChoiceItems(labels, -1) { _, index -> selected.clear(); selected.add(index) }
            } else {
                builder.setMultiChoiceItems(labels, null) { _, index, checked ->
                    if (checked) selected.add(index) else selected.remove(index)
                }
            }
            if (question.allowOther) builder.setNeutralButton("Write another answer") { _, _ -> showQuestion(gateway, brainId, question, true) }
            null
        } else {
            EditText(this).apply {
                hint = "Answer"
                inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE
                minLines = 3
                builder.setView(this)
            }
        }
        if (question.detail != null && !choosing) builder.setMessage(question.detail)
        // A choice dialog reserves its list for options. Keep any extra
        // context in the title so it cannot be lost during review.
        if (question.detail != null && choosing) builder.setTitle("${question.prompt}\n${question.detail}")
        val dialog = builder.show()
        questionDialog = dialog
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val text = written?.text?.toString()?.trim()
            if ((choosing && selected.size !in question.minSelections..question.maxSelections) || (!choosing && text.isNullOrBlank())) {
                if (written != null) written.error = "Enter an answer."
                else android.widget.Toast.makeText(this, "Choose ${question.minSelections}–${question.maxSelections} option(s).",
                    android.widget.Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            dialog.dismiss()
            submitQuestion(gateway, brainId, question, selected.sorted().map { question.options[it].id }, text)
        }
    }

    private fun submitQuestion(gateway: OmniGatewayClient, brainId: String, question: MobileQuestion, options: List<String>, text: String?) {
        if (client !== gateway || selectedBrain?.id != brainId || checkingQuestions) return
        checkingQuestions = true
        updateActivityControls()
        executor.execute {
            try {
                gateway.answerQuestion(brainId, question, options, text)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingQuestions = false
                    setStatus("Answer saved.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingQuestions = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun updateToolReviewButton() {
        reviewToolButton.visibility = if (chatActive && pendingToolReviews.isNotEmpty()) View.VISIBLE else View.GONE
        reviewToolButton.isEnabled = !reviewingTool && !cancelRequested && openedToolReview == null
        reviewToolButton.text = if (pendingToolReviews.size > 1) "Review tool (${pendingToolReviews.size})" else "Review tool"
    }

    private fun clearToolReview() {
        reviewingTool = false
        pendingToolReviews.clear()
        toolReviewDialog?.dismiss()
        openedToolReview = null
        updateToolReviewButton()
    }

    private fun openOutstandingToolReview() {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (reviewingTool || openedToolReview != null) return
        reviewingTool = true
        updateToolReviewButton()
        executor.execute {
            try {
                val reference = gateway.outstandingToolReviews(brainId).firstOrNull()
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    reviewingTool = false
                    updateToolReviewButton()
                    if (reference == null) setStatus("No outstanding phone tool reviews.") else openToolReview(reference)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    reviewingTool = false
                    setStatus(friendlyError(error))
                    updateToolReviewButton()
                }
            }
        }
    }

    private fun openToolReview(reference: MobileToolReviewReference? = null) {
        val gateway = client ?: return
        val afterTurn = reference != null
        val brainId = (if (afterTurn) selectedBrain?.id else activeBrainId) ?: return
        val turnId = reference?.turnId ?: activeTurnId ?: return
        val actionId = reference?.actionEventId ?: pendingToolReviews.firstOrNull() ?: return
        if (reviewingTool || cancelRequested || openedToolReview != null) return
        val ownerStillSelected = { client === gateway && selectedBrain?.id == brainId && (afterTurn || activeTurnId == turnId) }
        reviewingTool = true
        updateToolReviewButton()
        executor.execute {
            try {
                val review = gateway.toolReview(brainId, turnId, actionId)
                main.post {
                    if (!ownerStillSelected()) return@post
                    reviewingTool = false
                    if (cancelRequested || !afterTurn && actionId !in pendingToolReviews) {
                        updateToolReviewButton()
                        return@post
                    }
                    openedToolReview = review
                    val dialog = android.app.AlertDialog.Builder(this)
                        .setTitle("${review.toolId} · ${review.action}")
                        .setMessage(listOfNotNull(review.advisory, review.argumentDetails).joinToString("\n\n"))
                        .setPositiveButton("Approve once") { _, _ -> resolveToolReview(gateway, brainId, turnId, review, true, afterTurn) }
                        .setNegativeButton("Decline") { _, _ -> resolveToolReview(gateway, brainId, turnId, review, false, afterTurn) }
                        .setNeutralButton("Close", null)
                        .create()
                    toolReviewDialog = dialog
                    dialog.setOnDismissListener {
                        if (toolReviewDialog === dialog) {
                            toolReviewDialog = null
                            openedToolReview = null
                            updateToolReviewButton()
                        }
                    }
                    updateToolReviewButton()
                    dialog.show()
                }
            } catch (error: Exception) {
                main.post {
                    if (!ownerStillSelected()) return@post
                    reviewingTool = false
                    setStatus(friendlyError(error))
                    updateToolReviewButton()
                }
            }
        }
    }

    private fun resolveToolReview(gateway: OmniGatewayClient, brainId: String, turnId: String, review: MobileToolReview,
        approve: Boolean, afterTurn: Boolean) {
        val ownerStillSelected = { client === gateway && selectedBrain?.id == brainId && (afterTurn || activeTurnId == turnId) }
        if (!ownerStillSelected() || openedToolReview != review ||
            !afterTurn && review.actionEventId !in pendingToolReviews || reviewingTool || cancelRequested) return
        reviewingTool = true
        updateToolReviewButton()
        executor.execute {
            try {
                val state = gateway.resolveToolReview(brainId, turnId, review, approve)
                main.post {
                    if (!ownerStillSelected()) return@post
                    reviewingTool = false
                    if (state != "approval-required") pendingToolReviews.remove(review.actionEventId)
                    setStatus(if (state == "approval-required") "The review changed. Open the new proposal."
                        else if (state == "failed") "The approved tool did not complete."
                        else if (approve) "Tool approval recorded." else "Tool declined.")
                    updateToolReviewButton()
                }
            } catch (error: Exception) {
                main.post {
                    if (!ownerStillSelected()) return@post
                    reviewingTool = false
                    setStatus(friendlyError(error))
                    updateToolReviewButton()
                }
            }
        }
    }

    private fun updateBestWorkPreview() {
        val branchIndex = branchIndices.getOrNull(bestWorkBranch.selectedItemPosition)
        val branch = bestWork?.branches?.firstOrNull { it.index == branchIndex }
        bestWorkPreview.text = if (branch == null) "Direction applies to all branches."
            else "${branch.state}\n${branch.text ?: "No draft yet."}"
        bestWorkSteer.visibility = if (bestWork?.active == true && chatActive) View.VISIBLE else View.GONE
        bestWorkSteer.isEnabled = !steeringBestWork && !cancelRequested
    }

    private fun sendBestWorkSteer(broadcast: Boolean = false) {
        val work = bestWork?.takeIf { it.active } ?: return
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val turnId = activeTurnId ?: return
        if (steeringBestWork || cancelRequested) return
        val original = messageInput.text.toString()
        val text = original.trim()
        if (text.isBlank()) { setStatus("Write a direction in the chat field first."); return }
        stopVoiceAudio()
        val branch = if (broadcast) null else branchIndices.getOrNull(bestWorkBranch.selectedItemPosition)?.takeIf { it >= 0 }
        steeringBestWork = true
        updateBestWorkPreview()
        executor.execute {
            try {
                gateway.steerBestWork(brainId, turnId, work.episodeId, branch, text)
                main.post {
                    if (client !== gateway || activeTurnId != turnId) return@post
                    steeringBestWork = false
                    if (messageInput.text.toString() == original) messageInput.text.clear()
                    setStatus(if (branch == null) "Direction sent to all branches." else "Direction sent to branch ${branch + 1}.")
                    updateBestWorkPreview()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || activeTurnId != turnId) return@post
                    steeringBestWork = false
                    setStatus(friendlyError(error))
                    updateBestWorkPreview()
                }
            }
        }
    }

    private fun steerReply() {
        if (bestWork?.active == true) { sendBestWorkSteer(broadcast = true); return }
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val predecessor = activeTurnId ?: return
        if (pausingTurn || cancelRequested || warmingTurnId != null) return
        val original = messageInput.text.toString()
        val input = original.trim()
        if (input.isEmpty()) { setStatus("Write a direction in the chat field first."); return }
        stopVoiceAudio()
        val turnId = UUID.randomUUID().toString()
        warmingTurnId = turnId
        setStatus("Steer requested; waiting for the original reply’s safe boundary…")
        updateActivityControls()
        executor.execute {
            var failure: Exception? = null
            try {
                gateway.streamChat(brainId, input, turnId, replacesTurnId = predecessor) { frame ->
                    main.post {
                        if (client !== gateway || selectedBrain?.id != brainId) return@post
                        if (warmingTurnId == turnId) {
                            if (frame !is ChatFrame.InputAccepted && frame !is ChatFrame.Token &&
                                frame !is ChatFrame.ReplyCommitted && frame !is ChatFrame.Result) return@post
                            if (cancelRequested || (activeTurnId != predecessor && activeTurnId != null)) return@post
                            warmingTurnId = null
                            chatActive = true
                            activeBrainId = brainId
                            activeTurnId = turnId
                            turnOutcome = null
                            cancelRequested = false
                            stopAcknowledged = false
                            pausingTurn = false
                            showBestWork(null)
                            clearToolReview()
                            if (messageInput.text.toString() == original) messageInput.text.clear()
                            appendMessage("human", input, true)
                            currentBrainText = StringBuilder()
                            currentBrainBubble = appendMessage("brain", "", true).apply { tag = "reply:$turnId" }
                            stopButton.isEnabled = true
                            setStatus("Steered reply started.")
                            updateActivityControls()
                        }
                        if (activeTurnId == turnId) consumeFrame(frame)
                    }
                }
            } catch (error: Exception) { failure = error }
            main.post {
                if (client !== gateway || selectedBrain?.id != brainId) return@post
                if (activeTurnId == turnId) finishChat(failure)
                else if (warmingTurnId == turnId) {
                    warmingTurnId = null
                    setStatus(failure?.let { friendlyError(it) } ?: "Studio did not accept the Steer. Queued messages were kept.")
                    updateActivityControls()
                }
            }
        }
    }

    private fun finishChat(error: Exception?) {
        val completedVoiceTurn = voiceTurn?.takeIf { it.id == activeTurnId }
        voiceTurn = null
        if (completedVoiceTurn != null && error is GatewayException && error.status == 401) {
            disconnectLocally()
            showPairPanel("This device pairing was revoked. Pair again in Studio.")
            return
        }
        val stopWasRequested = cancelRequested
        val wasCancelled = stopAcknowledged || error is GatewayTurnException && error.cancelled
        chatActive = false
        checkingResume = false
        activeTurnId = null
        val completedBrainId = activeBrainId
        activeBrainId = null
        stopButton.isEnabled = false
        updateBestWorkPreview()
        if (pendingToolReviews.isNotEmpty() && turnOutcome == null) turnOutcome = "approval-required"
        clearToolReview()
        currentBrainBubble = null
        if (turnOutcome in setOf("suspended", "detached", "steered", "approval-required")) {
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
        if (completedVoiceTurn != null) {
            val usable = error == null && !stopWasRequested && !wasCancelled &&
                turnOutcome !in setOf("failed", "suspended", "detached", "steered", "no-reply", "approval-required")
            voice.receiveReply(completedVoiceTurn.result.takeIf { usable }, completedVoiceTurn.ticket)
        }
        val next = queuedMessages.peekFirst()
        if (error == null && !stopWasRequested && !wasCancelled && warmingTurnId == null &&
            turnOutcome !in setOf("suspended", "detached", "native-stop", "stopped", "cancelled", "steered", "approval-required") &&
            next != null && next.brainId == completedBrainId && selectedBrain?.id == completedBrainId) {
            queuedMessages.removeFirst(); startChat(next.text)
        }
    }

    private fun pauseTurn() {
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val turnId = activeTurnId ?: return
        if (pausingTurn || cancelRequested || warmingTurnId != null) return
        stopVoiceAudio()
        pausingTurn = true
        updateActivityControls()
        executor.execute {
            try {
                val requested = gateway.pause(brainId, turnId)
                main.post {
                    if (client !== gateway || activeTurnId != turnId) return@post
                    pausingTurn = requested
                    setStatus(if (requested) "Waiting for Studio to save the paused reply…" else "This turn can’t pause at its current point.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || activeTurnId != turnId) return@post
                    pausingTurn = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun stopCurrentTurn() {
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val turnId = activeTurnId ?: return
        stopVoiceAudio()
        val replacement = warmingTurnId
        cancelRequested = true
        stopButton.isEnabled = false
        setStatus("Stop requested · awaiting Studio's turn acknowledgement…")
        executor.execute {
            try {
                if (replacement != null) runCatching { gateway.cancel(brainId, replacement) }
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

    private fun showTaskFiles() {
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        if (chatActive || learningActive || draftTaskFiles.isEmpty()) return
        val items = draftTaskFiles.toList()
        android.app.AlertDialog.Builder(this).setTitle("Task attachments")
            .setItems(items.map { it.displayName }.toTypedArray()) { _, index ->
                val file = items[index]
                android.app.AlertDialog.Builder(this).setTitle("Remove attachment?")
                    .setMessage(file.displayName).setNegativeButton("Cancel", null)
                    .setPositiveButton("Remove") { _, _ ->
                        if (client !== gateway || selectedBrain?.id != brain.id || chatActive) return@setPositiveButton
                        executor.execute {
                            try {
                                gateway.removeTaskFile(brain.id, file.id)
                                main.post {
                                    if (client !== gateway || selectedBrain?.id != brain.id) return@post
                                    draftTaskFiles.removeAll { it.id == file.id }
                                    updateActivityControls()
                                }
                            } catch (error: Exception) {
                                main.post { if (client === gateway && selectedBrain?.id == brain.id) setStatus(friendlyError(error)) }
                            }
                        }
                    }.show()
            }.setNegativeButton("Close", null).show()
    }

    private fun taskCaptureTarget(allowPendingScreen: Boolean = false, allowVoice: Boolean = false): CaptureTarget? {
        val brain = selectedBrain ?: return null
        val gateway = client ?: return null
        if (screen != CompanionScreen.CHAT || brain.readiness != "ready" || historyLoading ||
            checkingResume || chatActive || learningActive || liveObservation != null ||
            (!allowPendingScreen && screenConsent.pending) || (!allowVoice && (voice.isBusy || approvedVoiceStart != null))) return null
        return CaptureTarget(gateway, brain.id)
    }

    private fun foregroundChat(): Boolean =
        resumed && (Build.VERSION.SDK_INT < 29 || topResumed) && screen == CompanionScreen.CHAT

    private fun voiceTarget(allowVoice: Boolean = false): CaptureTarget? {
        if (!foregroundChat() || pendingCamera != null || activeMicrophone != null || captureReview != null ||
            queuedMessages.isNotEmpty() || draftTaskFiles.isNotEmpty() || uploadingTaskFile || buildingOnHost || mergingOnHost) return null
        return taskCaptureTarget(allowVoice = allowVoice)
    }

    private fun updateVoiceControl() {
        voiceConversationButton.text = if (voice.isBusy) "Stop voice" else "Voice conversation"
        voiceConversationButton.isEnabled = voice.isBusy || voiceTarget() != null
        interruptVoicePlaybackButton.visibility = if (voice.stage == VoiceConversation.Stage.SPEAKING) View.VISIBLE else View.GONE
    }

    private fun showVoiceNotice(notice: String?) {
        voiceConversationStatus.text = notice.orEmpty()
        voiceConversationStatus.visibility = if (notice == null) View.GONE else View.VISIBLE
    }

    private fun chooseVoice() {
        val target = voiceTarget() ?: return
        if (!ForegroundVoiceAudio.isSupported(this)) {
            showVoiceNotice("Voice requires Android 12 or higher and an on-device speech recognition service.")
            return
        }
        AlertDialog.Builder(this).setTitle("Start voice conversation?")
            .setMessage("Android recognizes speech on this device and sends finished transcripts to ${selectedBrain?.displayName ?: "Studio"}. The Interrupt button stops the reply. Spoken interruption also uses the mic during playback on a supported echo-controlled route; it measures sound locally without recognizing or sending it. Wait for Listening before speaking your next message.")
            .setNegativeButton("Cancel", null)
            .setNeutralButton("Start voice") { _, _ -> approveVoice(target, allowSpokenInterrupt = false) }
            .setPositiveButton("With spoken interruption") { _, _ -> approveVoice(target, allowSpokenInterrupt = true) }
            .show()
    }

    private fun approveVoice(target: CaptureTarget, allowSpokenInterrupt: Boolean) {
        if (voiceTarget() != target) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), VOICE_PERMISSION_REQUEST)
        } else {
            approvedVoiceStart = ApprovedVoiceStart(target, allowSpokenInterrupt)
            main.post { startApprovedVoice() }
        }
    }

    private fun startApprovedVoice() {
        val approval = approvedVoiceStart ?: return
        val target = approval.target
        if (!foregroundChat() || !hasWindowFocus()) return
        approvedVoiceStart = null
        if (voiceTarget() != target || checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) return
        val audio = ForegroundVoiceAudio(this) { foregroundChat() && hasWindowFocus() }
        val epoch = ++voiceCheckEpoch
        val verifiedAudio = object : CompanionVoiceAudio by audio {
            override fun prepare(ready: (String?) -> Unit) {
                checkVoicePairing(target, epoch) { audio.prepare(ready) }
            }
        }
        voice.start(verifiedAudio, allowSpokenInterrupt = approval.allowSpokenInterrupt) { text, ticket ->
            if (voiceTarget(allowVoice = true) != target || !hasWindowFocus()) false
            else { startChat(text, voiceTicket = ticket); true }
        }
    }

    private fun checkVoicePairing(target: CaptureTarget, epoch: Long, initial: (() -> Unit)? = null) {
        if (!voice.isBusy || voiceCheckEpoch != epoch || client !== target.gateway || selectedBrain?.id != target.brainId) return
        executor.execute {
            val failure = runCatching { target.gateway.checkVoicePairing() }.exceptionOrNull()
            main.post {
                if (!voice.isBusy || voiceCheckEpoch != epoch || client !== target.gateway || selectedBrain?.id != target.brainId) return@post
                if (failure != null) {
                    stopVoiceAudio("Voice stopped because the paired Studio connection could not be confirmed.")
                    if (failure is GatewayException && failure.status == 401) {
                        disconnectLocally()
                        showPairPanel("This device pairing was revoked. Pair again in Studio.")
                    }
                    return@post
                }
                initial?.invoke()
                if (voice.isBusy && voiceCheckEpoch == epoch) {
                    nextVoiceCheck = Runnable { checkVoicePairing(target, epoch) }.also { main.postDelayed(it, 4_000) }
                }
            }
        }
    }

    private fun endVoiceChecks() {
        ++voiceCheckEpoch
        nextVoiceCheck?.let { main.removeCallbacks(it) }
        nextVoiceCheck = null
    }

    private fun stopVoiceAudio(notice: String? = null) {
        approvedVoiceStart = null
        voice.stop(notice)
    }

    private fun stopVoiceByUser() {
        val cancel = voiceTurn?.let { voice.isWaiting(it.ticket) } == true
        stopVoiceAudio()
        if (cancel) stopCurrentTurn()
    }

    private fun liveTarget(allowPendingScreen: Boolean = false): CaptureTarget? {
        if (!foregroundChat() || pendingCamera != null || activeMicrophone != null || captureReview != null) return null
        return taskCaptureTarget(allowPendingScreen)
    }

    private fun updateLiveObservationControl() {
        liveObservationButton.text = when (liveStage) {
            ForegroundLiveObservation.Stage.OPENING, ForegroundLiveObservation.Stage.ACTIVE -> "Stop live observation"
            ForegroundLiveObservation.Stage.STOPPING -> "Ending live observation…"
            else -> if (screenConsent.pending) "Waiting for Android screen permission…" else "Live observation"
        }
        liveObservationButton.isEnabled = foregroundChat() && when (liveStage) {
            ForegroundLiveObservation.Stage.OPENING, ForegroundLiveObservation.Stage.ACTIVE -> true
            ForegroundLiveObservation.Stage.STOPPING -> false
            else -> liveTarget() != null
        }
    }

    private fun showLiveNotice(text: String) {
        liveObservationStatus.text = text
        liveObservationStatus.visibility = View.VISIBLE
    }

    private fun chooseLiveObservation() {
        val target = liveTarget() ?: return
        val brainName = selectedBrain?.displayName ?: return
        val sources = LiveObservationSource.entries
        showLiveConsent(AlertDialog.Builder(this).setTitle("Live observation")
            .setItems(sources.map { it.title }.toTypedArray()) { _, index ->
                if (liveTarget() != target) return@setItems
                val source = sources[index]
                val name = source.title.lowercase()
                val screenDetails = if (source == LiveObservationSource.SCREEN)
                    " Android will show a separate screen-sharing confirmation." else ""
                showLiveConsent(AlertDialog.Builder(this).setTitle("Share live $name?")
                    .setMessage("Share the phone’s $name with $brainName in Studio working memory while this chat is in the foreground.$screenDetails This does not attach a file, send a message, or start Learn. You can stop at any time.")
                    .setNegativeButton("Cancel", null)
                    .setPositiveButton("Share live") { _, _ -> startLiveObservation(target, source) })
            }
            .setNegativeButton("Cancel", null))
    }

    private fun showLiveConsent(builder: AlertDialog.Builder) {
        val dialog = builder.create()
        liveConsent = dialog
        dialog.setOnDismissListener { if (liveConsent === dialog) liveConsent = null }
        dialog.show()
    }

    @Suppress("DEPRECATION")
    private fun startLiveObservation(target: CaptureTarget, source: LiveObservationSource, screenGrant: LiveScreenGrant? = null) {
        liveConsent = null
        if (liveTarget() != target) return
        val permission = when (source) {
            LiveObservationSource.MICROPHONE -> Manifest.permission.RECORD_AUDIO
            LiveObservationSource.CAMERA -> Manifest.permission.CAMERA
            LiveObservationSource.SCREEN -> null
        }
        if (source == LiveObservationSource.SCREEN && screenGrant == null) {
            requestLiveScreen(target)
            return
        }
        if (permission != null && checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(permission), LIVE_OBSERVATION_PERMISSION_REQUEST)
            return
        }
        val rotation = (if (Build.VERSION.SDK_INT >= 30) display?.rotation ?: 0 else windowManager.defaultDisplay.rotation) * 90
        val observation = ForegroundLiveObservation(applicationContext, target.gateway, target.brainId, source, rotation, screenGrant) report@{ stage, notice ->
            if (isFinishing || isDestroyed) return@report
            liveStage = stage
            if (stage == ForegroundLiveObservation.Stage.ENDED) liveObservation = null
            if (client === target.gateway && selectedBrain?.id == target.brainId) showLiveNotice(notice)
            else liveObservationStatus.visibility = View.GONE
            updateActivityControls()
        }
        liveObservation = observation
        observation.start()
    }

    @Suppress("DEPRECATION")
    private fun requestLiveScreen(target: CaptureTarget) {
        if (!screenConsent.request(target)) return
        try {
            val manager = getSystemService(MediaProjectionManager::class.java) ?: error("No MediaProjection service.")
            startActivityForResult(manager.createScreenCaptureIntent(), LIVE_SCREEN_PERMISSION_REQUEST)
        } catch (_: Exception) {
            screenConsent.resolve(null, SystemClock.elapsedRealtime())
            showLiveNotice("Android could not open its screen sharing picker.")
        }
        updateActivityControls()
    }

    @Suppress("DEPRECATION")
    private fun startApprovedScreenObservation() {
        val focused = foregroundChat() && hasWindowFocus()
        val target = liveTarget(allowPendingScreen = true)
        val approval = screenConsent.take(target, foreground = focused, now = SystemClock.elapsedRealtime()) ?: return
        if (target == null) return
        try {
            val size = if (Build.VERSION.SDK_INT >= 30) {
                val bounds = windowManager.maximumWindowMetrics.bounds
                boundedLiveScreenSize(bounds.width(), bounds.height())
            } else {
                val metrics = DisplayMetrics()
                windowManager.defaultDisplay.getRealMetrics(metrics)
                boundedLiveScreenSize(metrics.widthPixels, metrics.heightPixels)
            }
            val grant = LiveScreenGrant(approval, size, resources.configuration.densityDpi.coerceAtLeast(1))
            startLiveObservation(target, LiveObservationSource.SCREEN, grant)
        } catch (_: Exception) {
            showLiveNotice("Android could not prepare this screen for live sharing.")
            updateActivityControls()
        }
    }

    private fun stopLiveObservation(message: String = "Live observation ended.", cancelPicker: Boolean = true) {
        liveConsent?.dismiss()
        liveConsent = null
        // Only the outstanding OS chooser can survive its own Activity pause.
        if (cancelPicker) screenConsent.cancel() else screenConsent.discardApproved()
        liveObservation?.stop(message)
    }

    private fun chooseTaskAttachment() {
        val target = taskCaptureTarget() ?: return
        AlertDialog.Builder(this).setTitle("Attach to this task")
            .setItems(arrayOf("Choose file", "Take photo", "Record microphone")) { _, index ->
                if (taskCaptureTarget() != target) return@setItems
                when (index) {
                    0 -> chooseExperience(taskOnly = true)
                    1 -> takeTaskPhoto(target)
                    2 -> startTaskMicrophone(target)
                }
            }
            .setNegativeButton("Cancel", null).show()
    }

    @Suppress("DEPRECATION")
    private fun takeTaskPhoto(target: CaptureTarget) {
        if (pendingCamera != null || activeMicrophone != null || captureReview != null) return
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), TASK_CAMERA_PERMISSION_REQUEST)
            return
        }
        var localCapture: CapturedTaskMedia? = null
        try {
            val directory = File(cacheDir, "task-camera")
            if (!directory.isDirectory && !directory.mkdirs()) throw IOException("Could not open the private camera directory.")
            val file = File.createTempFile("photo-", ".jpg", directory)
            val media = CapturedTaskMedia(file, CapturedTaskMediaKind.PHOTO)
            localCapture = media
            val output = FileProvider.getUriForFile(this, "$packageName.capture", file)
            pendingCamera = PendingCamera(target, media, output)
            // The foreground camera app owns the shutter. Use full-size output, never the returned thumbnail.
            val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
                putExtra(MediaStore.EXTRA_OUTPUT, output)
                clipData = ClipData.newRawUri("Camera photo", output)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
            }
            startActivityForResult(intent, CAMERA_REQUEST)
        } catch (_: Exception) {
            clearPendingCamera()?.media?.discard()
            localCapture?.discard()
            setStatus("Could not open the phone camera. You can still attach a photo file.")
        }
    }

    private fun clearPendingCamera(): PendingCamera? {
        val pending = pendingCamera ?: return null
        pendingCamera = null
        runCatching {
            revokeUriPermission(pending.uri, Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
        }
        return pending
    }

    @Suppress("DEPRECATION")
    private fun startTaskMicrophone(target: CaptureTarget) {
        if (pendingCamera != null || activeMicrophone != null || captureReview != null) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), MICROPHONE_PERMISSION_REQUEST)
            return
        }
        var recorder: MediaRecorder? = null
        var media: CapturedTaskMedia? = null
        try {
            val file = File.createTempFile("omni-microphone-", ".m4a", cacheDir)
            val capture = CapturedTaskMedia(file, CapturedTaskMediaKind.MICROPHONE)
            media = capture
            val input = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) MediaRecorder(this) else MediaRecorder()
            recorder = input
            input.setAudioSource(MediaRecorder.AudioSource.MIC)
            input.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
            input.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
            input.setAudioSamplingRate(44_100)
            input.setAudioChannels(1)
            input.setAudioEncodingBitRate(96_000)
            input.setOutputFile(file.absolutePath)
            // The main-thread deadline finalizes a reviewable clip; the
            // recorder's own cap is a watchdog if that thread stalls.
            input.setMaxDuration(62_000)
            input.setOnInfoListener { source, event, _ ->
                if (activeMicrophone?.recorder === source && event == MediaRecorder.MEDIA_RECORDER_INFO_MAX_DURATION_REACHED) {
                    discardMicrophone()
                    setStatus("Microphone recording reached its limit and was discarded.")
                }
            }
            input.setOnErrorListener { source, _, _ ->
                if (activeMicrophone?.recorder === source) {
                    discardMicrophone()
                    setStatus("Microphone recording was interrupted. Nothing was attached.")
                }
            }
            input.prepare()
            input.start()
            activeMicrophone = ActiveMicrophone(target, capture, input)
            main.postDelayed(microphoneLimit, 60_000)
            recordingDialog = AlertDialog.Builder(this).setTitle("Recording microphone")
                .setMessage("Up to 60 seconds. Nothing is sent while recording.")
                .setPositiveButton("Stop recording") { _, _ -> stopMicrophone() }
                .setNegativeButton("Cancel") { _, _ -> discardMicrophone() }
                .setOnCancelListener { discardMicrophone() }
                .show()
            recordingDialog?.setCanceledOnTouchOutside(false)
        } catch (_: Exception) {
            if (activeMicrophone != null) discardMicrophone() else {
                runCatching { recorder?.release() }
                media?.discard()
            }
            setStatus("Could not start the microphone. Check permission and try again.")
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val granted = grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED
        if (requestCode == VOICE_PERMISSION_REQUEST) {
            if (screen == CompanionScreen.CHAT) showVoiceNotice(if (granted) "Microphone allowed. Choose Voice conversation again to begin."
                else "Microphone access is off. Allow it in Android Settings to use voice.")
            return
        }
        if (requestCode == LIVE_OBSERVATION_PERMISSION_REQUEST) {
            // Permission may have put this Activity in the background. A callback never starts capture.
            if (taskCaptureTarget() != null) showLiveNotice(if (granted)
                "Permission granted. Choose Live observation again to begin."
            else "Sensor access is off. Allow it in Android Settings to share live.")
            return
        }
        if (requestCode == TASK_CAMERA_PERMISSION_REQUEST) {
            if (taskCaptureTarget() != null) setStatus(if (granted) "Camera allowed. Choose Take photo again to begin."
            else "Camera access is off. Allow it in Android Settings to take a photo.")
            return
        }
        if (requestCode != MICROPHONE_PERMISSION_REQUEST || taskCaptureTarget() == null) return
        setStatus(if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED)
            "Microphone allowed. Choose Record microphone again to start."
        else "Microphone access is off. Allow it in Android Settings to record.")
    }

    private fun endMicrophone(): ActiveMicrophone? {
        val active = activeMicrophone ?: return null
        activeMicrophone = null
        main.removeCallbacks(microphoneLimit)
        recordingDialog?.dismiss()
        recordingDialog = null
        return active
    }

    private fun stopMicrophone() {
        val active = endMicrophone() ?: return
        val finished = runCatching { active.recorder.stop() }.isSuccess
        runCatching { active.recorder.release() }
        if (finished) reviewCapture(active.media, active.target)
        else {
            active.media.discard()
            setStatus("No microphone clip was recorded. Try again.")
        }
    }

    private fun discardMicrophone() {
        val active = endMicrophone() ?: return
        runCatching { active.recorder.stop() }
        runCatching { active.recorder.release() }
        active.media.discard()
    }

    private fun reviewCapture(media: CapturedTaskMedia, target: CaptureTarget) {
        if (taskCaptureTarget() != target) { media.discard(); return }
        discardCaptureReview()
        captureReview = media
        val photo = media.kind == CapturedTaskMediaKind.PHOTO
        captureReviewDialog = AlertDialog.Builder(this)
            .setTitle(if (photo) "Photo ready" else "Microphone clip ready")
            .setMessage("Attach uploads the original to Studio for this draft. The brain only receives it when you send the message.")
            .setNegativeButton("Discard") { _, _ -> discardCaptureReview() }
            .setOnCancelListener { discardCaptureReview() }
            .setPositiveButton(if (photo) "Attach photo" else "Attach clip") { _, _ ->
                captureReview = null
                captureReviewDialog = null
                if (taskCaptureTarget() != target) { media.discard(); return@setPositiveButton }
                uploadFile(target.gateway, target.brainId, media.kind.displayName, taskOnly = true) { progress ->
                    media.transmit { name, mime, size, source ->
                        target.gateway.uploadExperience(target.brainId, name, mime, size, source, taskOnly = true, onProgress = progress)
                    }
                }
            }.show()
    }

    private fun discardCaptureReview() {
        captureReviewDialog?.dismiss()
        captureReviewDialog = null
        captureReview?.discard()
        captureReview = null
    }

    private fun chooseExperience(taskOnly: Boolean = false) {
        if (learningActive || taskOnly && chatActive) return
        stopVoiceAudio()
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            // Preserve arbitrary provider MIME types, including .skill ZIPs.
        }
        startActivityForResult(intent, if (taskOnly) ATTACHMENT_REQUEST else EXPERIENCE_REQUEST)
    }

    @Deprecated("Kept for API 26 compatibility with the framework picker")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == LIVE_SCREEN_PERMISSION_REQUEST) {
            val approval = data.takeIf { resultCode == RESULT_OK }
            val owner = screenConsent.resolve(approval, SystemClock.elapsedRealtime())
            if (owner != null && owner == taskCaptureTarget(allowPendingScreen = true)) {
                if (approval == null) showLiveNotice("Screen sharing was not approved. Nothing was shared.")
                else startApprovedScreenObservation()
            } else screenConsent.discardApproved()
            updateActivityControls()
            return
        }
        if (requestCode == CAMERA_REQUEST) {
            val pending = clearPendingCamera() ?: return
            if (resultCode == RESULT_OK) reviewCapture(pending.media, pending.target)
            else pending.media.discard()
            return
        }
        if (requestCode == BUILD_FILES_REQUEST) {
            if (resultCode == RESULT_OK && data != null) {
                val clips = data.clipData
                val uris = if (clips != null) (0 until clips.itemCount).mapNotNull { clips.getItemAt(it).uri }
                    else listOfNotNull(data.data)
                stageBuildFiles(uris)
            }
            return
        }
        if (requestCode == EXPORT_BACKUP_REQUEST) {
            val pending = pendingBackup
            pendingBackup = null
            if (resultCode == RESULT_OK && pending != null) data?.data?.let { saveBackup(it, pending) }
            return
        }
        if (requestCode == GENERATED_MEDIA_SAVE_REQUEST) {
            val pending = pendingGallerySave
            pendingGallerySave = null
            if (pending != null) {
                val uri = data?.data
                if (resultCode == RESULT_OK && uri != null) saveGeneratedMedia(uri, pending)
                else pending.file.delete()
            }
            return
        }
        if (requestCode == IMPORT_BACKUP_REQUEST) {
            if (resultCode == RESULT_OK) data?.data?.let { importBackup(it) }
            return
        }
        if (requestCode !in setOf(EXPERIENCE_REQUEST, ATTACHMENT_REQUEST) || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        runCatching {
            contentResolver.takePersistableUriPermission(
                uri,
                data.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        }
        learnExperience(uri, taskOnly = requestCode == ATTACHMENT_REQUEST)
    }

    private fun learnExperience(uri: Uri, taskOnly: Boolean) {
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        if (learningActive || taskOnly && chatActive) return
        val metadata = fileMetadata(uri)
        uploadFile(gateway, brain.id, metadata.name, taskOnly) { progress ->
            val input = contentResolver.openInputStream(uri)
                ?: throw IOException("Android could not open this file.")
            input.use {
                gateway.uploadExperience(brain.id, metadata.name, metadata.mimeType, metadata.bytes, it,
                    taskOnly = taskOnly, onProgress = progress)
            }
        }
    }

    private fun uploadFile(
        gateway: OmniGatewayClient,
        brainId: String,
        fileName: String,
        taskOnly: Boolean,
        transfer: ((Long, Long?) -> Unit) -> JSONObject,
    ) {
        learningActive = true
        uploadingTaskFile = taskOnly
        updateActivityControls()
        attachButton.isEnabled = false
        learnProgress.visibility = View.VISIBLE
        learnProgress.progress = 0
        setStatus(if (taskOnly) "Attaching $fileName…" else "Reading $fileName without loading it all into RAM…")
        executor.execute {
            try {
                val result = transfer { written, total ->
                    if (total != null && total > 0) {
                        val progress = ((written.toDouble() / total.toDouble()) * 100).roundToInt()
                            .coerceIn(0, 100)
                        main.post {
                            if (client !== gateway || selectedBrain?.id != brainId || !learningActive) return@post
                            learnProgress.progress = progress
                            setStatus("Streaming $fileName · $progress%")
                        }
                    }
                }
                val file = if (taskOnly) gateway.taskFileReceipt(result) else null
                val summary = if (file == null) OmniGatewayClient.experienceReceipt(result, fileName).summary
                    else "Attached ${file.displayName} to this task."
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    if (file != null) draftTaskFiles.add(file) else appendActivityCard(summary)
                    setStatus(summary)
                    finishLearning()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    if (!taskOnly) appendActivityCard("Learning outcome not confirmed. Review Studio before retrying: ${friendlyError(error)}")
                    setStatus(friendlyError(error))
                    finishLearning()
                }
            }
        }
    }

    private fun finishLearning() {
        learningActive = false
        uploadingTaskFile = false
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
        stopLiveObservation()
        stopVoiceAudio()
        showVoiceNotice(null)
        discardMicrophone()
        discardCaptureReview()
        clearPendingCamera()?.media?.discard()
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
        updateLiveObservationControl()
        updateVoiceControl()
    }

    private fun showConnectionPanel() {
        stopLiveObservation("Live observation stopped when you left chat.")
        stopVoiceAudio("Voice stopped when you left chat.")
        discardMicrophone()
        discardCaptureReview()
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
        stopLiveObservation()
        stopVoiceAudio()
        voiceTurn = null
        client?.disconnectActiveChat()
        client = null
        clearSession()
        brains = emptyList()
        selectedBrain = null
        loadedBrainId = null
        historyGeneration++; historyLoading = false; historyRetryNeeded = false; hasOlderMessages = false; nextBeforeSequence = null
        queuedMessages.clear()
        chatActive = false
        checkingResume = false
        showBestWork(null)
        activeTurnId = null; activeBrainId = null; learningActive = false
        warmingTurnId = null
        uploadingTaskFile = false
        draftTaskFiles.clear()
        copyingBackup = false
        buildingOnHost = false
        preparingBuildFiles = false
        buildMaterials.clear()
        buildMaterialLabel = null
        mergingOnHost = false
        checkingMergeOperations = false
        pendingBackup = null
        clearToolReview()
        resetQuestions()
        resetInstanceControls()
        resetBrainMap()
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

    private fun interruptMicrophone() {
        if (activeMicrophone != null) {
            discardMicrophone()
            setStatus("Microphone recording stopped when chat left the foreground. Nothing was attached.")
        }
    }

    @android.annotation.TargetApi(29)
    override fun onTopResumedActivityChanged(isTopResumedActivity: Boolean) {
        super.onTopResumedActivityChanged(isTopResumedActivity)
        topResumed = isTopResumedActivity
        if (!isTopResumedActivity) {
            stopLiveObservation("Live observation stopped when chat left the foreground.", cancelPicker = false)
            stopVoiceAudio("Voice stopped when chat left the foreground.")
            interruptMicrophone()
        } else startApprovedScreenObservation()
        updateActivityControls()
    }

    override fun onResume() {
        super.onResume()
        resumed = true
        startApprovedScreenObservation()
        updateActivityControls()
    }

    override fun onPause() {
        resumed = false
        stopLiveObservation("Live observation stopped when chat left the foreground.", cancelPicker = false)
        stopVoiceAudio("Voice stopped when chat left the foreground.")
        updateActivityControls()
        interruptMicrophone()
        discardCaptureReview()
        super.onPause()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            startApprovedScreenObservation()
            startApprovedVoice()
            updateActivityControls()
        } else {
            stopVoiceAudio("Voice stopped when chat lost focus.")
            if (liveObservation?.source == LiveObservationSource.SCREEN) stopLiveObservation("Screen sharing stopped when chat lost focus.")
        }
    }

    override fun onDestroy() {
        stopLiveObservation()
        stopVoiceAudio()
        clearPendingCamera()?.media?.discard()
        if (Build.VERSION.SDK_INT >= 33) nativeBackRegistration?.let { Api33Back.unregister(this, it) }
        client?.disconnectActiveChat()
        pendingGallerySave?.file?.delete()
        pendingGallerySave = null
        executor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        private const val EXPERIENCE_REQUEST = 7101
        private const val ATTACHMENT_REQUEST = 7102
        private const val IMPORT_BACKUP_REQUEST = 7103
        private const val EXPORT_BACKUP_REQUEST = 7104
        private const val BUILD_FILES_REQUEST = 7105
        private const val CAMERA_REQUEST = 7106
        private const val MICROPHONE_PERMISSION_REQUEST = 7107
        private const val GENERATED_MEDIA_SAVE_REQUEST = 7110
        private const val LIVE_OBSERVATION_PERMISSION_REQUEST = 7108
        private const val TASK_CAMERA_PERMISSION_REQUEST = 7109
        private const val LIVE_SCREEN_PERMISSION_REQUEST = 7111
        private const val VOICE_PERMISSION_REQUEST = 7112
    }
}
