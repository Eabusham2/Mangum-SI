import type { IpcMain, IpcMainInvokeEvent } from "electron";

type Handler = (event: IpcMainInvokeEvent, ...args: any[]) => any;

/** Capture the real registered service boundary; never a second implementation of brain operations. */
export class RemoteHostRegistry {
  private readonly handlers = new Map<string, Handler>();
  private restore?: () => void;

  install(ipc: Pick<IpcMain, "handle" | "removeHandler">): void {
    if (this.restore) throw new Error("The remote service registry is already installed.");
    const handle = ipc.handle.bind(ipc), remove = ipc.removeHandler.bind(ipc);
    ipc.handle = (channel, listener) => {
      // Only keep a callback after Electron accepted its registration.
      handle(channel, listener); this.handlers.set(channel, listener);
    };
    ipc.removeHandler = channel => { remove(channel); this.handlers.delete(channel); };
    this.restore = () => { ipc.handle = handle; ipc.removeHandler = remove; };
  }

  invoke(event: IpcMainInvokeEvent, channel: string, args: unknown[]): Promise<unknown> {
    const handler = this.handlers.get(channel);
    if (!handler) return Promise.reject(new Error("This host does not provide that Studio operation."));
    // The authenticated gateway supplies the actual host Studio frame. The
    // existing handler still performs all normal policy, CAS and ownership checks.
    try { return Promise.resolve(handler(event, ...args)); }
    catch (error) { return Promise.reject(error); }
  }

  close(): void { this.restore?.(); this.restore = undefined; this.handlers.clear(); }
}

/** Real installed protocol adapters, including their existing integrity and permission checks. */
export class RemoteHostProtocolRegistry {
  private readonly handlers = new Map<string, (request: Request) => Response | Promise<Response>>();
  private restore?: () => void;
  install(protocol: { handle(scheme: string, handler: (request: Request) => Response | Promise<Response>): void }): void {
    if (this.restore) throw new Error("The remote protocol registry is already installed.");
    const handle = protocol.handle.bind(protocol);
    protocol.handle = (scheme, handler) => { handle(scheme, handler); this.handlers.set(`${scheme}:`, handler); };
    this.restore = () => { protocol.handle = handle; };
  }
  async response(request: Request): Promise<Response> {
    const scheme = new URL(request.url).protocol;
    const handler = this.handlers.get(scheme);
    if (!handler) return new Response("This host does not provide that artifact protocol.", { status: 404 });
    return handler(request);
  }
  close(): void { this.restore?.(); this.restore = undefined; this.handlers.clear(); }
}
