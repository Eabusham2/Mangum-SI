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

The [Back controls](navigation.md) return to the connection overview while retaining your chat state.

## Learn from a file

Choose **Learn** and select a document, media file, ZIP, or `.skill` bundle. Studio processes the upload using its learning pipeline. Check the result for warnings or rejected content.

Learn adds training material. To attach a file only for a particular chat task, use **Attach** in Studio.

For skills with supporting references or scripts, upload the complete ZIP or `.skill` bundle. Scripts are read as learning material; uploading them does not run them.

## Actions to complete in Studio

Use the desktop workspace to:

- Approve tool actions or answer a structured question.
- Steer a reply or resume suspended work.
- Build, merge, export, or configure a brain.
- Change RAM, context, tools, connections, or API settings.
- Explore the Brain map.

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
