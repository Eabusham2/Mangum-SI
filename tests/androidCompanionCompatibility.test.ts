/** Android native source contracts only: not compilation, device, gateway, or model proof. */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const base = "mobile/android/app/src/";
const client = readFileSync(`${base}main/java/ai/omniagi/companion/OmniGatewayClient.kt`, "utf8");
const activity = readFileSync(`${base}main/java/ai/omniagi/companion/MainActivity.kt`, "utf8");
const layout = readFileSync(`${base}main/res/layout/activity_main.xml`, "utf8");
const gateway = readFileSync("src/main/mobileGateway.ts", "utf8");
const nativeFixture = readFileSync("tests/mobile/android/instrumented/java/ai/omniagi/companion/CompanionProtocolTest.kt", "utf8");
const section = (source: string, start: string, end: string) => source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start)));

describe("Android companion current mobile protocol source", () => {
  it("uses the real protocol2/schema1 and versioned package identity", () => {
    expect(gateway).toContain("protocolVersion: 2");
    expect(client).toContain('value.optInt("protocolVersion", -1) == 2');
    expect(client).toContain('value.optInt("schemaVersion", -1) == 1');
    expect(client).toContain("validatePairingResponse(response)");
    expect(client).toContain('samePersistentBrain');
    expect(client).toContain("OmniAGI-Android/${BuildConfig.VERSION_NAME}");
    expect(readFileSync("mobile/android/app/build.gradle.kts", "utf8")).toContain("buildConfig = true");
  });

  it("fences stream brain, turn and sequence before public callbacks, with explicit terminal receipt", () => {
    expect(client).toContain('event.optString("brainId") == brainId && event.optString("turnId") == turnId');
    expect(client).toContain('envelope.optString("turnId") == turnId');
    expect(client).toContain("if (sequence <= lastSequence) return false");
    expect(client).toContain("raw.toDouble() == raw.toLong().toDouble()");
    const stream = section(client, "    fun streamChat(", "    fun disconnectActiveChat");
    expect(stream.indexOf("if (!guard.accept(envelope)) continue")).toBeLessThan(stream.indexOf("frame?.let(onFrame)"));
    expect(stream).toContain("guard.finish()");
    expect(client).toContain("require(!terminal)");
    expect(client).toContain("if (!terminal) throw GatewayTurnException");
    expect(stream).toContain("connection.readTimeout = 0");
  });

  it("handles exact committed replies and post-reply learning without manufacturing text", () => {
    for (const kind of ["chat-input-accepted", "chat-reply-committed", "chat-phase", "modality-preview"])
      expect(client).toContain(`"${kind}" ->`);
    expect(activity).toContain("is ChatFrame.ReplyCommitted");
    expect(activity).toContain("currentBrainText = StringBuilder(frame.content)");
    expect(activity).toContain("is ChatFrame.Phase -> setStatus(frame.label)");
    expect(client).toContain("else -> null"); // Unknown future frames are ignored, not interpreted as prose.
  });

  it("treats Stop as a request rather than disconnecting or claiming an acknowledgement", () => {
    const stop = section(activity, "    private fun stopCurrentTurn", "    private fun chooseExperience");
    expect(stop).toContain("val brainId = activeBrainId ?: return");
    expect(stop).toContain("val requested = gateway.cancel(brainId, turnId)");
    expect(stop).toContain("if (requested > 0)");
    expect(stop).toContain("No active matching turn was found");
    expect(stop).toContain("Stop not confirmed");
    expect(stop).not.toMatch(/disconnectActiveChat|queuedMessages.clear|stopAcknowledged = true/);
    expect(activity).toContain("val wasCancelled = stopAcknowledged || error is GatewayTurnException && error.cancelled");
  });

  it("keeps queue and typed disposition on suspended, detached, steered, native-stop, and failures", () => {
    const finish = section(activity, "    private fun finishChat", "    private fun stopCurrentTurn");
    expect(finish).toContain('if (pendingToolReviews.isNotEmpty() && turnOutcome == null) turnOutcome = "approval-required"');
    expect(finish).toContain('turnOutcome in setOf("suspended", "detached", "steered", "approval-required")');
    expect(finish).toContain("error == null && !stopWasRequested && !wasCancelled");
    expect(finish).toContain('turnOutcome !in setOf("suspended", "detached", "native-stop", "stopped", "cancelled", "steered", "approval-required")');
    expect(finish).toContain("next.brainId == completedBrainId && selectedBrain?.id == completedBrainId");
    expect(activity).toContain('frame.generationEnd in setOf("native-stop", "stopped", "cancelled")');
    expect(activity).toContain("private data class QueuedMessage(val brainId: String, val text: String)");
  });

  it("pages earlier history using receipt cursors, including empty action-only pages", () => {
    expect(client).toContain('messages?limit=$limit$cursor');
    expect(client).toContain("next < beforeSequence");
    expect(client).not.toContain("messages.isEmpty()");
    const earlier = section(activity, "    private fun loadEarlierHistory", "    private fun updateActivityControls");
    expect(earlier).toContain("client !== gateway || selectedBrain?.id != brain.id || historyGeneration != generation || nextBeforeSequence != before");
    expect(earlier).toContain("if (displayedMessageIds.add(message.id))");
    expect(earlier).toContain("hasOlderMessages = page.hasOlder; nextBeforeSequence = page.nextBeforeSequence");
    expect(layout).toContain('android:id="@+id/loadEarlierButton"');
  });

  it("keeps in-flight brain ownership and drafts rather than allowing stale responses to mix", () => {
    expect(activity).toContain("brainSpinner.isEnabled = !chatActive && !learningActive && queuedMessages.isEmpty()");
    expect(activity).toContain("client === gateway && activeBrainId == brain.id && activeTurnId == turnId");
    expect(activity).toContain("generation != historyGeneration");
    expect(activity).toContain("if (client == null || brain.readiness != \"ready\" || historyLoading) return");
    const learning = section(activity, "    private fun uploadFile(", "    private fun metadata(");
    expect(learning).toContain("if (client !== gateway || selectedBrain?.id != brainId || !learningActive) return@post");
  });

  it("Learn accepts archive/skill MIME types and never relabels ingestion as confirmed weight changes", () => {
    const picker = section(activity, "    private fun chooseExperience", "    @Deprecated(\"Kept for API 26");
    expect(picker).toContain('type = "*/*"');
    expect(picker).not.toContain("EXTRA_MIME_TYPES");
    expect(client).toContain("encodePath(fileName)");
    expect(client).toContain('.replace("+", "%20")');
    expect(client).toContain("Studio reported complete source coverage");
    expect(client).toContain("Review coverage and learning results in Studio");
    expect(activity).toContain("Learning outcome not confirmed");
    expect(layout).toContain('android:text="Learn"');
  });

  it("has native protocol fixtures ready for the SDK without claiming they ran here", () => {
    for (const name of ["requiresProtocolTwoAndValidPairCredentials", "exactTurnFenceRejectsForeignStreamAndTerminal",
      "ignoresDuplicateSequenceAndAllowsUnknownFutureEventKinds", "eofAndAnyNonblankPostTerminalDataAreNotSuccess",
      "rejectsNegativeFractionalAndUnsafeSequences", "parsesCommittedReplyAndSavingPhaseWithoutInventingPublicTokens",
      "uploadReceiptNeverClaimsWeightsChangedFromTransportSuccess"]) expect(nativeFixture).toContain(name);
    expect(nativeFixture).toContain("CompanionStreamGuard");
  });
});
