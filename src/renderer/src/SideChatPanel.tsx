import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode } from "react";
import type { SideChatApi, SideChatDock as Dock, SideChatSnapshot, SideChatWindowDragPhase } from "../../shared/sideChat";
import { Icon } from "./icons";
import { DictationMicButton } from "./DictationMicButton";
import { useComposerDictation } from "./useComposerDictation";
import { usePointerFocusStyles } from "./usePointerFocusStyles";
import "./sideChat.css";

type Placement = Dock | "float";
interface Position { x: number; y: number; width: number; height: number }
const initial: Position = { x: 24, y: 28, width: 460, height: 490 };
const nearby = (rect: DOMRect, x: number, y: number): Dock | undefined =>
  y >= rect.bottom - 64 ? "bottom" : x <= rect.left + 56 ? "left" : x >= rect.right - 56 ? "right" : undefined;
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);
const closed = (value: SideChatSnapshot | undefined) => value?.state === "closed" ? undefined : value;

function useSideSnapshot(api: SideChatApi | undefined, id: string, standalone: boolean) {
  const [snapshot, setSnapshot] = useState<SideChatSnapshot>();
  useEffect(() => {
    if (!api) return;
    let active = true, observed = false;
    const off = api.onChange(value => {
      if ((standalone ? value.id : value.parentId) !== id) return;
      observed = true;
      setSnapshot(closed(value));
    });
    void (standalone ? api.get(id) : api.current(id)).then(value => {
      if (active && !observed) setSnapshot(closed(value));
    }).catch(() => { if (active && !observed) setSnapshot(undefined); });
    return () => { active = false; off(); };
  }, [api, id, standalone]);
  return snapshot && (standalone ? snapshot.id === id : snapshot.parentId === id) ? snapshot : undefined;
}

export function SideChatLayout({ parentId, api, hidden = false, children }: {
  parentId: string; api?: SideChatApi; hidden?: boolean; children: ReactNode
}) {
  const snapshot = useSideSnapshot(api, parentId, false);
  const shell = useRef<HTMLDivElement>(null);
  const [placement, setPlacement] = useState<Placement>("float");
  const [preview, setPreview] = useState<Dock>();
  const [windowPreview, setWindowPreview] = useState<Dock>();
  const [position, setPosition] = useState<Position>(initial);
  const gesture = useRef<{ kind: "drag" | "resize"; x: number; y: number; start: Position; moved?: boolean; dock?: Dock } | undefined>(undefined);
  const visible = !hidden && snapshot && !snapshot.detached;
  const pushed = visible ? preview ?? (placement === "float" ? undefined : placement) :
    !hidden && snapshot?.detached ? windowPreview : undefined;
  useLayoutEffect(() => { if (snapshot?.dock) setPlacement(snapshot.dock); }, [snapshot?.id, snapshot?.dock]);
  useEffect(() => {
    setWindowPreview(undefined);
    if (!api || hidden || !snapshot?.detached) return;
    return api.onWindowDrag?.(event => {
      if (event.id !== snapshot.id || event.parentId !== parentId) return;
      const rect = shell.current?.getBoundingClientRect(), { x, y } = event;
      const dock = rect && x !== undefined && y !== undefined &&
        x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom ? nearby(rect, x, y) : undefined;
      setWindowPreview(dock);
      if (dock && event.dropId) void api.dropWindow(event.id, event.dropId, dock).catch(() => setWindowPreview(undefined));
    });
  }, [api, hidden, parentId, snapshot?.id, snapshot?.detached]);
  const variables = { "--side-x": `${position.x}px`, "--side-y": `${position.y}px`,
    "--side-width": `${position.width}px`, "--side-height": `${position.height}px` } as CSSProperties;
  const begin = (event: PointerEvent<HTMLElement>, kind: "drag" | "resize") => {
    if (!shell.current || event.button !== 0 || kind === "drag" && (event.target as HTMLElement).closest("button")) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    gesture.current = { kind, x: event.clientX, y: event.clientY, start: position };
  };
  const move = (event: PointerEvent<HTMLElement>) => {
    const current = gesture.current, rect = shell.current?.getBoundingClientRect();
    if (!current || !rect) return;
    const dx = event.clientX - current.x, dy = event.clientY - current.y;
    if (current.kind === "resize") {
      setPosition({ ...current.start,
        width: Math.max(300, Math.min(rect.width, current.start.width + (placement === "right" ? -dx : dx))),
        height: Math.max(280, Math.min(rect.height, current.start.height + (placement === "bottom" ? -dy : dy))) });
      return;
    }
    if (!current.moved && Math.abs(dx) + Math.abs(dy) < 5) return;
    if (!current.moved && placement !== "float") {
      current.start = { ...position, x: event.clientX - rect.left - 70, y: event.clientY - rect.top - 14 };
      current.x = event.clientX; current.y = event.clientY;
    }
    current.moved = true; setPlacement("float");
    const x = current.start.x + event.clientX - current.x, y = current.start.y + event.clientY - current.y;
    setPosition({ ...current.start, x: Math.max(0, Math.min(rect.width - 120, x)), y: Math.max(0, Math.min(rect.height - 44, y)) });
    current.dock = nearby(rect, event.clientX, event.clientY); setPreview(current.dock);
  };
  const end = (dropped: boolean) => {
    const current = gesture.current; gesture.current = undefined; setPreview(undefined);
    if (dropped && current?.kind === "drag" && current.moved) setPlacement(current.dock ?? "float");
  };
  return <div ref={shell} className="side-chat-shell" hidden={hidden} data-push={pushed} style={variables}>
    <div className="side-chat-main">{children}</div>
    {visible && api ? <SideChatPanel key={snapshot.id} snapshot={snapshot} api={api} placement={placement}
      setPlacement={setPlacement} drag={{ onPointerDown: event => begin(event, "drag"), onPointerMove: move,
        onPointerUp: () => end(true), onPointerCancel: () => end(false) }}
      resize={{ onPointerDown: event => begin(event, "resize"), onPointerMove: move,
        onPointerUp: () => end(true), onPointerCancel: () => end(false) }} /> : null}
  </div>;
}

type PointerProps = Pick<React.HTMLAttributes<HTMLElement>, "onPointerDown" | "onPointerMove" | "onPointerUp" | "onPointerCancel" | "onLostPointerCapture">;
function SideChatPanel({ snapshot, api, placement, setPlacement, drag, resize }: {
  snapshot: SideChatSnapshot; api: SideChatApi; placement: Placement | "detached";
  setPlacement?(value: Placement): void; drag?: PointerProps; resize?: PointerProps;
}) {
  const [draft, setDraft] = useState(snapshot.draft), [confirmClose, setConfirmClose] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const log = useRef<HTMLOListElement>(null);
  const nativeDrag = useRef<{ pointer: number; frame?: number } | undefined>(undefined);
  const blocked = busy || snapshot.state !== "open" || snapshot.mergePending === true || confirmClose;
  const dictation = useComposerDictation({ owner: snapshot.id, shortcut: null, enabled: !blocked,
    input: draft, onInput: setDraft, onSend: () => undefined, onError: setError });
  useEffect(() => api.onCloseRequest(id => { if (id === snapshot.id) setConfirmClose(true); }), [api, snapshot.id]);
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight; }, [snapshot.turns.length]);
  useEffect(() => {
    if (!snapshot.draft) setDraft("");
    else if (snapshot.state === "sending" || snapshot.error) setDraft(snapshot.draft);
  }, [snapshot.draft, snapshot.state, snapshot.error]);
  const run = async (work: () => Promise<unknown>) => {
    setBusy(true); setError("");
    try { await work(); } catch (failure) { setError(errorText(failure)); }
    finally { setBusy(false); }
  };
  const send = () => { if (!blocked && draft.trim()) void run(() => api.send(snapshot.id, draft.trim())); };
  const dragWindow = (phase: SideChatWindowDragPhase) => {
    void api.dragWindow(snapshot.id, phase, phase === "end" ? draft : undefined).catch(failure => setError(errorText(failure)));
  };
  const endWindowDrag = (event: PointerEvent<HTMLElement>, phase: "end" | "cancel") => {
    const active = nativeDrag.current;
    if (!active || active.pointer !== event.pointerId) return;
    nativeDrag.current = undefined;
    if (active.frame !== undefined) cancelAnimationFrame(active.frame);
    dragWindow(phase);
  };
  useEffect(() => () => {
    const active = nativeDrag.current;
    if (active?.frame !== undefined) cancelAnimationFrame(active.frame);
    if (active) void api.dragWindow(snapshot.id, "cancel").catch(() => undefined);
  }, [api, snapshot.id]);
  const headerDrag: PointerProps | undefined = placement === "detached" ? {
    onPointerDown: event => {
      if (event.button !== 0 || !event.isPrimary || nativeDrag.current || (event.target as HTMLElement).closest("button")) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      nativeDrag.current = { pointer: event.pointerId };
      dragWindow("start");
    },
    onPointerMove: event => {
      const active = nativeDrag.current;
      if (!active || active.pointer !== event.pointerId || active.frame !== undefined) return;
      active.frame = requestAnimationFrame(() => { active.frame = undefined; dragWindow("move"); });
    },
    onPointerUp: event => endWindowDrag(event, "end"),
    onPointerCancel: event => endWindowDrag(event, "cancel"),
    onLostPointerCapture: event => endWindowDrag(event, "cancel")
  } : drag;
  return <section className="side-chat-panel" data-placement={placement} aria-label="Temporary side chat">
    <header className="side-chat-header" {...headerDrag} title={placement === "detached" ? "Drag to a side or the bottom of the main chat to dock" : undefined}>
      <strong>{snapshot.title}</strong>
      <div className="side-chat-buttons">
        {placement === "detached"
          ? <button type="button" onClick={() => void run(() => api.dockBack(snapshot.id, draft))}>Dock back</button>
          : <>
              <select aria-label="Side chat placement" value={placement} onChange={event => setPlacement?.(event.currentTarget.value as Placement)}>
                <option value="float">Floating</option><option value="left">Dock left</option>
                <option value="right">Dock right</option><option value="bottom">Dock bottom</option>
              </select>
              <button type="button" onClick={() => void run(() => api.detach(snapshot.id, draft))}>Pop out</button>
            </>}
        <button type="button" aria-label="Close side chat" onClick={() => setConfirmClose(true)}><Icon name="close" size={15} /></button>
      </div>
    </header>
    <div className="side-chat-info">Temporary fork · Read-only · No agents or Best Work</div>
    <ol className="side-chat-log" ref={log} aria-live="polite" aria-label="Side chat messages">
      {snapshot.turns.map(turn => <li key={turn.id} data-context={snapshot.retainedTurnIds.includes(turn.id) ? "retained" : "evicted"}>
        <p><strong>You</strong> {turn.input}</p><p><strong>Brain</strong> {turn.output || "No reply."}</p>
      </li>)}
      {snapshot.state === "sending" ? <li>Thinking…</li> : null}
    </ol>
    {error || snapshot.error ? <p className="side-chat-warning" role="alert">{error || snapshot.error}</p> : null}
    {confirmClose ? <div className="side-chat-confirm" role="group" aria-label="Close or merge side chat">
      <p>Save a local transcript, or merge the conversation into the main brain.</p>
      <button type="button" disabled={busy} onClick={() => void run(() => api.finish(snapshot.id, "merge"))}>Merge to main</button>
      <button type="button" disabled={busy || snapshot.mergeUnconfirmed} onClick={() => void run(() => api.finish(snapshot.id, "close"))}>Close</button>
      <button type="button" disabled={busy} onClick={() => setConfirmClose(false)}>Keep open</button>
    </div> : null}
    <form className="composer side-chat-composer" onSubmit={event => { event.preventDefault(); send(); }}>
      <textarea rows={1} value={draft} disabled={blocked} placeholder="Ask in this side chat…"
        aria-label="Side chat message" data-chat-dictation-input="true"
        onChange={event => { dictation.cancel(); setDraft(event.currentTarget.value); }}
        onKeyDown={event => { if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
          event.preventDefault(); if (dictation.active) dictation.stop(); else send(); }} />
      <div className="composer__bottom">
        <span className="composer__input-count">{new TextEncoder().encode(draft).length || ""}</span>
        <DictationMicButton active={dictation.active} disabled={blocked} onStart={dictation.start}
          onStop={dictation.stop} onCancel={dictation.cancel} />
        <div className="composer__turn-choices"><button className="composer__submit" type="submit" disabled={blocked || dictation.active || !draft.trim()}>
          <Icon name="send" size={16} /> Send
        </button></div>
      </div>
    </form>
    {resize ? <div className="side-chat-grip" aria-hidden="true" {...resize} /> : null}
  </section>;
}

export function SideChatDetachedWindow({ api, id }: { api?: SideChatApi; id: string }) {
  usePointerFocusStyles();
  const snapshot = useSideSnapshot(api, id, true);
  return snapshot && api ? <SideChatPanel snapshot={snapshot} api={api} placement="detached" /> :
    <p role="status">Waiting for the temporary side chat…</p>;
}
