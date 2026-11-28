# Phone and tablet companions

Use Omni AGI Studio from an Android phone, iPhone, or iPad while your brain runs on its Studio host. The companion shares that brain's conversation, learning, and permissions.

## Install and pair

Use a companion package compatible with your Studio version. Android installation uses an APK; an iPhone or iPad requires an appropriately signed and provisioned app.

1. Keep Studio running and open a brain's **Settings → Phone companion**.
2. For a physical device, enable **Allow phones on this trusted local network**.
3. Choose **Pair a phone**.
4. Enter the complete displayed address and the one-time code in the companion.
5. Select a ready brain and open chat.

The code expires after five minutes. Choose **New pairing code** if it expires. Copy the complete address, including the part after `#`: it identifies this Studio installation's secure connection.

Pairing a physical device requires a reachable Studio host on the local network. HTTP addresses are only for local development and supported emulators. Keep the host awake and connected while using the companion.

## Chat and history

Messages stream into the same conversation shown in Studio. Use **Load earlier** to read older messages. The brain picker stays locked while a reply, learning upload, or queued messages belong to that brain.

During a reply, queue a follow-up. You can remove queued messages or send the next one when the app offers that action. If work is stopped or interrupted, the queue is kept for you to review.

**Stop** sends a request to Studio. Wait for its result before assuming the work stopped. If the connection drops, inspect the conversation and Studio's status before resending a message.

Use **Resume saved reply** to continue an exact detached turn on the host without sending the original message again. This can also continue a single queued inherited text reply when the brain is already loaded and any retained files have been approved in Studio. If you need to load the brain, reconnect a device, or resolve an approval, do that in Studio first. The brain picker shows the saved architecture and, for a single-profile Mini, its BPW.

During a reply you started or resumed on this device, expand **Best Work** to see branch drafts. Select one branch or **All branches**, type a direction in the message field, and choose **Steer with draft**. **Queue** still sends a follow-up only after the current turn ends.

Outside Best Work, use **Steer reply with draft** to redirect an open reply you started on this device. If that reply has already finished or Studio cannot hand it off, the draft is not sent as a new turn.

When **Review tool** is available, it shows the exact request that this phone can **Approve once** or **Decline**, even if the reply finishes before the review expires. An approval does not change future permissions. Actions that require a separate consent or review, such as nested plugin or administrator actions, are reviewed in Studio.

Open **Questions** to answer ordinary task choices saved for the selected brain. Your answer is saved to the same brain on the host. Sensitive confirmations still open in Studio.

**Brain controls** shows the current host state and lets you explicitly Load or Unload a ready brain, review RAM and context, create and restore Recovery Points, and export a backup. Studio validates resource changes against the selected brain. **Brain Map** shows the saved regions and connections without loading neural weights.

Open **Brain settings** under **Brain controls** (then **More** on Android), or in the browser companion, to review background learning, Active mode, Best Work, the extra Best Work candidate count, and Auto-load. Confirm one change at a time; if Studio settings changed since your review, refresh before trying again. Changing Auto-load saves the preference without loading a brain now.

Open **Plugins and tool permissions** to review the selected brain's grants and installed plugins. You can request a tool permission, installed plugin version, or plugin access change. Studio shows the exact change on its own screen and does not apply it until approved there. Installing or editing plugin code, enabling native backend modules, and managing credentials or filesystem roots still require Studio's local controls.

Open **Generated media** in the same menu on a phone to browse saved images, audio, and videos for the selected brain. Choose a file explicitly to verify and download it, then open it in a supported viewer or save a copy. Refresh the list if the file's playback access expires. Use Studio for files over 1 GiB.

Open **Agents & native forks** to see the selected brain's direct native forks and recent external helpers. When the parent is idle and its permissions and resources allow it, confirm **Create saved fork** to make an unloaded child on Studio. This does not start a task. Use **Queue fork task** to send a message that can load and run the selected fork on Studio when resources are ready. It does not start a merge.

To return learned state to a parent, select **Review merge** and confirm the exact fork, parent, and changes shown. The fork is kept. Studio rechecks both saved revisions and refuses a changed or conflicting review. Stop is available before applying starts; refresh the job before retrying an interrupted merge.

Use **Attach** to take a photo or record a short microphone clip for your draft. For continuous input instead, open **Live observation** in chat, select **Microphone** or **Camera**, and confirm. If the device asks for camera or microphone permission, grant it and choose **Live observation** again to begin. On Android, choose **Screen** and approve the system picker. On iPhone or iPad, **App screen** shares only the Omni companion in the foreground; **Full device screen** uses Apple's broadcast picker to share across apps on a provisioned device. It can include visible notifications. Screen sharing does not include audio. Studio receives temporary working observations, not attachments or learning material. Stop with **Stop live** or the system sharing indicator; switching brains, disconnecting, or leaving chat stops the share. Only the separately approved iOS full-device broadcast can continue after switching apps.

For a spoken back-and-forth, select **Voice conversation** in foreground chat. Android requires Android 12 or newer and an on-device recognizer; iPhone and iPad require on-device recognition for the selected language. The app sends the finished transcript as a normal message on Studio and reads the completed reply aloud using the platform voice. It keeps your typed draft. Tap **Interrupt** to stop playback and listen again, or opt into **spoken interruption** at the start to do that hands-free on a supported echo-controlled audio route. That option measures sound locally during playback; it does not recognize or send speech until playback stops. Leaving the foreground stops local audio. **Stop voice** also asks Studio to stop a pending reply started by that voice session.

On Android and iOS, open **Brain controls → Training & Evolution** to review saved runs. On a quiet, loaded brain, you can confirm Nap, train from text you enter, or learn from retained replay if the brain supports it. These isolated runs do not install automatically. Refresh the saved runs, then review and confirm any Stop, Install, or Rollback that Studio offers. Use Studio to register protected evaluation data or inspect detailed errors; the phone never sends host file paths.

Use **Import backup** on the connection overview to send an `.omni` file to Studio. Phone exports are self-contained; they can contain private saved content. Studio handles both operations, and imported brains start unloaded.

Use **Build** on the connection overview to create a brain on Studio. Choose an architecture and, for Mini, a BPW. You can add initial files and choose whether to personalize before confirming. The same paired device can see or remove files it staged for a Build that has not started. **Merge** combines compatible saved brains on Studio while leaving the parents intact.

The [Back controls](navigation.md) return to the connection overview while retaining your chat state.

## Use a browser

Generate a new pairing code in **Settings → Phone companion**, then choose
**Open browser companion**. If you're on another device, open the host's
approved HTTPS address with `/companion/` appended before any `#` fingerprint.
Your browser must trust the host certificate; the browser does not use the
native app's certificate pin. Pairing belongs to the current tab, so reloading
requires a fresh code. Browser pairings expire and can be revoked from Studio;
they are not stored in the native companion pairing file.

The browser uses Studio for inference and training. It can chat, pause, stop,
resume or steer an eligible reply, inspect and steer Best Work, adjust RAM and
context, view the saved Brain Map, and manage recovery points. It also supports
Build, Merge, Learn, portable backup import/export, and the same guarded
Training & Evolution commands. Under **Brain controls**, choose a current
backup, original backup, or private archive with Recovery Points. Each download
requires confirmation. A browser without streaming Save As should use Studio for large exports.

Use **Start voice conversation** if your browser supports speech recognition and playback. After you confirm, the browser listens for one utterance, sends its final text to the selected brain on Studio, and speaks the saved reply on your device. Your typed draft is kept. With **Hands-free interrupt** enabled, a supported echo-cancelled microphone checks sound levels locally while the brain replies or the browser speaks. Playback stops, or the current reply settles, before recognition starts; speak your direction when **Listening** appears. If the device cannot support this, **Interrupt playback** and **Stop reply** still work. The browser's speech service may process microphone audio online; raw voice audio is not sent to Studio by this feature. This is separate from native brain audio and from **Live observation**.

In the browser conversation, **Capture media** can record short microphone,
camera or screen clips where the browser offers those permissions. Review the
clip, then attach it to the next message. Clips are not sent automatically or
used as training material, and this is not a continuous live call. **Questions**
and **Tool approvals** use the same limited review rules as the phone apps.
The browser also supports staging initial files before Build and pausing,
resuming, or stopping eligible saved Merge operations.

For continuous input, open **Live observation** on a loaded brain. Select
camera, microphone, or screen and approve the browser's request. Studio
receives frames as temporary working observations. They are not attachments,
don't start a training job, and don't automatically send a message or start a
two-way call. Choose **End live observation** to stop. Availability depends
on the browser, its permissions, and the host runtime. Unmeasured visual
streams use Studio's conservative fallback.

Use **Saved generated media** to open an image, play audio or video your
browser supports, or save an available file. The browser fetches the selected
brain's output from Studio. Large files can use streaming Save As where the
browser supports it; otherwise use Studio.

Use **Accelerators** under the phone's brain controls, or **Accelerator
allocation** in the browser, to review the host's detected devices and confirm
an allocation. Studio still checks fit and device compatibility.

## Learn from a file

Choose **Learn** and select a document, media file, ZIP, or `.skill` bundle. Studio processes the upload using its learning pipeline. Check the result for warnings or rejected content.

Learn adds training material and keeps a private source copy on Studio so a
paused dataset can resume from the same bytes. Use **Attach** to add a task-only
file to the next message without starting learning. Remove an unneeded file
from the pending attachments before sending.

For skills with supporting references or scripts, upload the complete ZIP or `.skill` bundle. Scripts are read as learning material; uploading them does not run them.

## Actions to complete in Studio

Use the desktop workspace to:

- Handle sensitive approvals or confirmations that are not available on the phone.
- Review multiple inherited replies, resume inherited work that was paused again or has prior actions, and adjust advanced device, connection, and permission settings.
- Inspect individual stored connections or live activity in the full Brain Map.

The companion shows status when work needs attention in Studio.

## Disconnect or revoke access

Use the companion's disconnect control to leave its connection. In Studio, use the **Paired devices** list to revoke a device, or choose **Stop mobile access** to close the gateway. Pair again to reconnect after access is revoked.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Cannot connect | Studio is running, local-network access is enabled, both devices can reach each other, and the host firewall permits the connection. |
| Pairing code rejected | Request a new code and enter it before it expires. |
| Certificate or address error | Copy the entire address from this Studio installation again. |
| Reply interrupted | Check the host and network, then inspect history before sending again. |
| Brain cannot be selected | Finish or stop current work and review its queued messages. |
| Learning reports warnings | Review the source format and receipt in Studio; use a complete bundle for multi-file skills. |

## Build a companion from source

Developer instructions: [Android](../../mobile/android/README.md) · [iPhone and iPad](../../mobile/ios/README.md).

The companion API uses schema 1 and protocol 2. See the client source and [integration reference](INTEGRATIONS.md) when implementing another client.
