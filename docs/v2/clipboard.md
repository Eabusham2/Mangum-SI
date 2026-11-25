# Instance and host clipboards

Omni AGI Studio exposes two separate text-only tools so a private brain-local
clipboard cannot silently become authority over the computer clipboard:

- `studio.clipboard` accepts only `scope: instance`. It is Auto by default,
  still follows the instance's current tool policy, and never touches the OS
  clipboard.
- `system.clipboard` accepts only `scope: host`. It is Off by default. Host
  Read, Write, and Clear remain risky under Auto and use the ordinary exact
  approval path.

Both tools expose `capabilities`, `read`, `write`, and `clear`. Every request
must state its exact scope. A scope mismatch is rejected before adapter
dispatch; it cannot borrow the other tool's permission.

## Use the clipboard

Ask the brain to keep a piece of text in its own clipboard for later, or to copy or read text on your computer. Enable **System clipboard** in **Tools & permissions** for the latter and review any approval.

Both clipboards support plain text. Writing or clearing the system clipboard can replace what you copied in another app. The brain's own clipboard is included in its saved data and may contain private text.

## Instance clipboard

The instance clipboard stores complete, unsanitized `text/plain` bytes in the
brain's owned `clipboard/` workspace. Writes and clears create immutable
content-addressed versions and durable exact-request receipts. Reusing a
request ID with the same content returns its prior receipt; changing the
content under that ID is rejected.

Reads are bounded UTF-8 pages with a version/revision/hash-bound continuation
cursor. `capabilities` exposes bounded version metadata so inherited versions
can be inspected explicitly. It does not paste historical clipboard content
into a hidden prompt.

Complete exports, copies, recovery snapshots, and full merges stream the
SQLite ledger and exact blobs. Rekeying preserves current content and history.
A full merge chooses the first retained parent clipboard only when the new
target is still empty and retains the other parent versions. The clipboard
workspace contains no host permission, OS handle, session, or live effect.
Destination policy is applied independently: an external import uses safe
defaults and a full merge uses its reviewed destination access; a trusted
local duplicate follows Studio's general preserve-selected-policy contract but
receives its own policy revision history. Content is not sanitized and can
contain private text; review an export before sharing it.

## Host clipboard

The host route currently supports `text/plain` only:

- macOS uses fixed `/usr/bin/osascript` JXA with AppKit's explicit
  `NSPasteboardTypeString`, avoiding `pbcopy`'s RTF/EPS content sniffing.
- Windows uses the fixed system Windows PowerShell executable in STA mode and
  the installed `Get-Clipboard -Raw -TextFormatType UnicodeText` and
  `Set-Clipboard` cmdlets.
- A matching current Linux desktop session uses an already-installed, exact
  root-owned `/usr/bin/wl-copy` plus `/usr/bin/wl-paste`, or falls back to
  exact root-owned `/usr/bin/xclip` for an X11 display.
  Wayland writes use `wl-copy --foreground` with an explicit UTF-8 text MIME;
  reads use `wl-paste --no-newline`. X11 writes use `xclip -quiet -loops 0`;
  `-silent` is deliberately forbidden because xclip forks in silent mode.
  Studio tracks only the foreground child it created.

Studio does not use renderer `navigator.clipboard` or Electron `readText()` for
model tool calls. A host read runs in a killable helper, streams/discards bytes,
keeps only one bounded page in main-process memory, checks a prefix hash for a
continuation, and monitors helper resource use. A continuation proves the
already-read prefix, not that an unseen suffix remained unchanged.

Host Write and Clear persist exact content hashes and an effect intent before
dispatch, then recheck current owner, permission revision, cancellation, and
resource admission immediately before starting the OS adapter. A dispatched
mutation that loses its acknowledgement is retained as `write-uncertain` with
`retrySafe: false`; the same request is never automatically replayed. A
completed request also returns its retained receipt instead of writing twice.
Copied/imported pending effects become nonreplayable historical receipts.

Linux selection writes are not declared complete merely because stdin drained
or a child remained alive. A separate bounded helper reads the newly published
selection while retaining only a byte count and SHA-256 state; byte length and
hash must exactly match the dispatched UTF-8 bytes. A mismatch, lost selection,
cancellation, or timeout is a nonreplayable uncertain effect. Successful new
writes stop only Studio's prior owned holder or holders. Wayland Clear uses the
documented one-shot `wl-copy --clear`; X11 Clear publishes and verifies empty
text through a new owned foreground holder. Natural holder exit, replacement,
resource pressure, or Studio shutdown reconcile that exact child without
killing an unrelated clipboard owner. A completed holder may survive brain
Unload because it is an already-dispatched OS effect, but Unload confers no new
call authority. No PID, approval, or live holder is copied or exported.

Writing or clearing text can replace other formats currently held by the OS
clipboard. Image, rich-text, file-list, and custom clipboard formats are not
claimed in this version. No adapter is installed, downloaded, elevated, or
silently replaced with an unrestricted shell command.

## Host requirements

The computer clipboard needs a supported desktop session and its platform adapter. On Linux, install wl-clipboard for Wayland or xclip for X11 through your system's normal package manager. Studio reports the route it can use.

If a write is uncertain after an interruption, check the clipboard before repeating it. The app does not automatically repeat an uncertain write.
