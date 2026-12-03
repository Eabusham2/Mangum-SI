# Same-brain raw audio conversation input

Native conversation input delivers the captured audio to the same brain as
the chat. Paired audio/language training and real-device behavior are not yet
qualified.

## Input is audio, not an STT transcript

When Native input is selected, `LiveVoiceController` never starts the platform
recognizer. Real microphone PCM is segmented at sound/silence boundaries and
encoded as a complete WAV utterance; those boundaries do not infer words.
No caption, generated transcript, behavioral prompt or foreign model replaces
the actual audio input. During native calls the brain uses
`studio.voice-transcript / save` to write down the words it heard. The host
binds that tool result to the admitted audio turn and retains it in chat
history. It is model-authored text, not platform STT or a training target.
Until the current clip's transcript is saved, the Call player withholds its
spoken reply (including streamed speech); the text reply remains available.
Auto uses this same live capture path when the direct route, size and recent
generation speed qualify (see [voice routing](voice-routing.md)). An explicitly
selected unavailable Native route fails instead of falling back to STT.

`readyCapabilities()` refreshes current loaded-only metadata, without opening
a microphone or loading a brain. A failed constructor probe can be refreshed
after explicit Load. Start reuses the completed probe. Stop/dispose cannot
revive a pending start. Active input/output routes cannot change mid-call;
pace and live/buffered presentation can still change. Existing platform voice,
live/buffered output and barge-in behavior are kept.

## Trusted host boundary

Public `chat.sendAudio` accepts the typed `omni-native-audio-chat` request:
capture session, utterance ID, sequence, MIME, canonical raw base64, capture
time and optional source sample-rate/channel metadata. It accepts no pathname,
grant, model identity, transcript or hidden instructions.

An actual current main-owned microphone session is required. Its mind, state,
session grant, worker PID, modality and physical transport envelope are checked;
an arbitrary renderer session string or merely having OS microphone permission
does not create a lease. Revoked OS access is rejected on supported hosts.
Exact utterance sequence/hash retries are correlated; a different body or turn
cannot replace an existing claim.

Raw bytes use the same immutable `TaskAttachmentService` as ordinary file
attachments: stage, bind to the exact turn and resolve its verified descriptor.
There is no second blob or permission store. Staging alone does not learn or
launch dataset ingestion. The actual turn is the explicit sensory experience.
The internal `omni-native-audio-input` hashes its exact typed attachment and
capture metadata. It is not `sha256("")` or the hash of a display label.

Private paths and lease data remain main/native-owned. Renderer messages and
accepted receipts receive only `NativeAudioMessageInfo`: source/hash/MIME/byte
and measured coverage metadata. The original raw audio stays an owned task
attachment. Public saved-continuation presentation is also path-free.

## Same learned sensory and language owners

`native_audio_chat.py` verifies the immutable regular file, its full hash,
inode/size/timing and typed MIME, then uses the existing admitted audio codec
windows. Every source sample is visited; model-rate resampling and final padding
report actual sample/window counts. Resource admission and cancellation remain
active; unsupported containers fail rather than being labeled learned.

Each window enters this brain's real `modalities.perception_embedding`, its
ternary sensory lift and a bounded position-bound VSA accumulator. These are
transient activity tensors, not floating learned weight copies. One ordinary
`_admit_sensory_embedding` forms the sensory assembly, updates STDP/working
activity, automatic settling and replay. Connected-region observation shares
the ordinary transaction and atomic root save. There is no selector optimizer
update per packet or fabricated text target.

The normal `AdaptiveBrain.chat` action/language route uses that sensory cue,
real recalled neural activity and working state. The current text input is
truly empty and permitted only with the trusted typed audio identity. Its
language prompt contains actual recent tokens and structural role boundaries,
not a manufactured "Audio message" sentence. Action selection, Ponder and
tools use the ordinary learned route. Output may be primitive until trained.

Fast input learning and its complete sensory receipt commit together before
the reply. Normal prior-experience/self replay remains normal; raw audio does
not create a nonexistent transcript for slow language training. Exact accepted
retries read the admitted packed sensory assembly, not the raw audio or a
stored answer. Completed retries preserve ordinary no-effect-replay behavior.

## Queue, Steer, Stop and continuation

- Audio uses the existing serialized chat/action writer and stream IDs.
  The current lease and immutable attachment are revalidated after queue wait
  before new admission. A real prior accepted/completed receipt is not treated
  as a new microphone observation.
- Warm Steer uses the existing native boundary, not process replacement.
  An early unadmitted audio predecessor is carried as a private typed
  `TemporarySteeringContext.audioInputs` source, never empty-caption prose.
  Its current authority is rechecked and its audio enters temporary sensory
  conditioning. It is not a fabricated text lesson or blind duplicate admission.
  Fresh discards retired carry. Existing text carry is unchanged.
- Stop cancels the exact pending IO stage and/or ordinary turn, awaiting their
  owned boundaries. It does not erase an accepted input or terminate another
  writer. Stop during attachment binding cannot later start a neural call.
  Late OS/capture authorization results close their owned handles; an already
  stopped start cannot open another permission request.
- Accepted audio identity is validated through native suspension and resumed
  finalization. Saved conditioning/cursor resume without another microphone
  observation, source re-read, transcript or permission grant. Existing active
  external microphone policy still requires ending capture before Unload;
  its live device handle is not implicitly restored later.
- Copy/merge history preserves the original sealed audio identity and source
  owner. Current-owner aliases are separate. Already accepted cursor/ledger
  hashes must not be rewritten to a newly rekeyed public attachment manifest.
  Unadmitted copied work cannot inherit a live capture grant.

## Verification boundaries

Component checks decode WAV and encode supplied PCM without a microphone.
Synthetic neural admission and worker replies exercise sample coverage, tamper
and resource refusal, exact no-effect retries, authority checks, and
Queue/Steer/Stop and suspension identity. They do not run a native model.

Trained speech comprehension, meaningful audio-conditioned replies, packaged
device permission and playback behavior, and exact native continuation from
audio input remain unqualified. [Native App media observation](native-app-observation-media.md)
tests a different path. Audio input receipts are not a durable history record
for the compact Steer presentation.
