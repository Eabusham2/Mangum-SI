# Adobe connections

Omni AGI Studio can connect to **Creative Cloud Libraries** and **Adobe PDF Services**. Creative Cloud uses your Adobe account; PDF Services uses a separately configured document-processing connection.

An administrator first configures the eligible Adobe client in Omni's backend. After that, you sign in from **Tools & permissions → Creative Cloud**. If the backend is not configured, the connection is hidden or its **Connect account** button is unavailable.

## Connect your Creative Cloud account

1. Open **Creative Cloud** in **Tools & permissions**.
2. Choose **Connect account**.
3. Complete Adobe sign-in in the window that opens.
4. Return to Studio and check that the account says **Connected**.

Use **Cancel sign-in** to stop a pending attempt. If sign-in expires, choose **Reconnect account**. **Refresh accounts** updates the account status shown in Studio.

Connecting an account makes the service available. Give the brain the appropriate Adobe tool permission before asking it to use the connection.

## Use Creative Cloud Libraries

You can ask Omni to:

- List your libraries and their elements.
- Inspect a selected library or element's metadata.
- Create or rename a library.
- Add an RGB color element.
- Archive a selected element.
- Check the status of a submitted library operation.

For example: “Find my brand library and list its colors,” or “Create a library named Spring campaign.”

This connection covers Creative Cloud Libraries. Editing an open Photoshop, Illustrator or Premiere document requires a connector or permitted desktop action that supports that application. A Libraries connection by itself does not provide those controls.

Choose **Disconnect** to remove Omni's local account access. Omni also attempts Adobe token revocation; if Adobe cannot confirm it, the message directs you to manage the authorization in your Adobe account. Disconnecting keeps previously saved results.

## Work with PDFs

Adobe PDF Services processes documents in Adobe's cloud. Your administrator configures its credentials, processing region and retention settings. Provider charges may apply.

The document tool supports:

| Task | Available operations |
| --- | --- |
| Inspect a PDF | Document information and optional page-level information |
| Extract content | Text, tables, table/figure renditions, styling and character bounds where requested |
| Export | DOC, DOCX, PPTX, XLSX or RTF |
| Edit pages | Rotate or delete selected page ranges |
| Assemble documents | Combine PDFs or selected ranges in a chosen order, including reorder/insert/replace workflows |
| Fill forms | Apply supplied field values |
| Save results | Collect completed output and export a new file |

Original documents are preserved. An imported PDF is a saved input; explicit learning is a separate operation. A submitted provider job still needs to finish before its output can be collected.

Use the **Adobe PDF documents** tool permission for document work. Local import/export also needs file permission; cloud processing needs web permission.

## Saved results and interrupted work

Inputs, output files, returned metadata and operation history are retained with the brain. Private exports, copies and merges can include this data. Account credentials stay outside the brain archive.

You can review saved documents and results without reconnecting the account. A copied job record is history, not permission to resume cloud work under another device's account.

If a connection is lost after submission, a job can show **outcome unknown**. Inspect the retained job and provider state before making another submission. Stop cancels Omni's active transfer or wait, but work already submitted to Adobe may continue there.

## Administrator setup

Ordinary users only need the sign-in controls above. Client IDs, client secrets, callbacks and PDF configuration are set privately by the person managing the installation.

Omni reads `adobe-backend.json` in its device-data folder at startup. To use another file, set `OMNI_ADOBE_BACKEND_CONFIG` to an absolute path.

Use a regular file owned by the application user, with no symbolic links. On macOS/Linux, set permissions to `600` or stricter. On Windows, restrict the file and parent folder to the application user with filesystem permissions. Keep this file outside repositories, shared folders and brain exports.

A Creative Cloud configuration using a native PKCE client looks like this:

```json
{
  "format": "omni-adobe-backend",
  "version": 1,
  "creativeCloud": [{
    "id": "creative-cloud",
    "label": "Creative Cloud",
    "clientId": "YOUR_ELIGIBLE_ADOBE_CLIENT_ID",
    "redirectUri": "https://your-domain.example/adobe/callback",
    "authentication": "native-pkce",
    "enabled": true,
    "offlineAccess": false,
    "eligibleClientConfirmed": true,
    "retainedResultsAccepted": true
  }],
  "pdfServices": []
}
```

Use an eligible client and register the exact HTTPS callback path you control with Adobe. Native PKCE clients do not use a client secret. An eligible web-app registration uses `"authentication": "web-app"` and stores its `clientSecret` in this private file. Enable `offlineAccess` only when that account should authorize refresh access.

To configure PDF Services, add a profile to `pdfServices`:

```json
{
  "id": "pdf-services",
  "label": "Adobe PDF Services",
  "provider": "adobe-pdf-services",
  "region": "us",
  "enabled": true,
  "cloudProcessingAccepted": true,
  "retainedResultsAccepted": true,
  "credentials": {
    "clientId": "YOUR_PDF_CLIENT_ID",
    "clientSecret": "YOUR_PDF_CLIENT_SECRET"
  }
}
```

The processing region is `us` or `eu`. `requestTimeoutMs` is optional. For an existing profile, omitting credentials keeps the stored credential; `null` clears it. Do not put account access or refresh tokens in this file.

Restart Omni after editing the configuration. Saving a profile does not sign anyone in, upload documents or submit a paid job. Stable profile IDs keep unchanged account settings. Changing account identity, scopes, authentication or a client secret requires an explicit reconnect. Omitted profiles are disabled locally.

The file supports up to 64 profiles of each kind and a total size of 1 MiB. The secure store does not remove secrets from the configuration file, so keep the original file private too.

Provider references: [Creative Cloud Libraries](https://developer.adobe.com/creative-cloud-libraries/), [client setup](https://developer.adobe.com/creative-cloud-libraries/docs/integrate/setup/developer-credentials/), and [Adobe PDF Services](https://developer.adobe.com/document-services/docs/overview/pdf-services-api/gettingstarted/). Provider eligibility, scopes and account terms must match the client you configure.

## Tool reference

### Creative Cloud

The tool ID is `adobe.creative-cloud`. User sign-in and token management remain in Studio; the tool does not receive credentials.

| Action | Purpose |
| --- | --- |
| `accounts` | Read configured account status |
| `libraries`, `library` | List libraries or inspect one |
| `elements`, `element` | List elements or inspect one |
| `create-library`, `rename-library` | Create or rename a library |
| `create-color` | Add a self-contained RGB color element |
| `archive-element` | Archive the selected element |
| `operation-status` | Check an acknowledged asynchronous operation |
| `result` | Read a retained result locally |

The adapter uses Adobe's Libraries API at `https://cc-libraries.adobe.io/api/v1`. It accepts the declared action arguments, rather than arbitrary service URLs.

### PDF documents

The tool ID is `adobe.document`.

| Action | Purpose |
| --- | --- |
| `import`, `list`, `read` | Save a local input PDF, list retained documents or read byte pages |
| `submit` | Submit `inspect`, `extract`, `export`, `pages`, `combine` or `fill-form` |
| `status`, `collect` | Check an acknowledged job and collect complete output |
| `jobs`, `job` | Read local current or historical job records |
| `export-file` | Save output to a new local destination |

Page ranges are inclusive. `combine` accepts an ordered list of document IDs with optional ranges. `pages` accepts rotation angles of 90, 180 or 270 degrees, and page-deletion ranges. `export-file` does not overwrite an existing destination.

Operation IDs and content hashes identify saved results. A returned ID alone does not mean a cloud job has completed; use its status and collected output.
