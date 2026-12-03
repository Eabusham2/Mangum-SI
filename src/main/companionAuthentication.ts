import { randomUUID } from "node:crypto";
import type { CliModelClient } from "./cliModelClient";
import type { McpClientService } from "./mcpClient";
import type { CliModelAuthStatus, CliModelLoginProgress } from "../shared/cliModels";
import type { McpOAuthStatus } from "../shared/mcpAuth";

export type CompanionAuthProvider = "codex-cli" | "claude-cli" | "google-workspace" | "mcp-oauth";
export interface CompanionAuthRequest {
  brainId: string;
  deviceId: string;
  provider: CompanionAuthProvider;
  method?: "device" | "browser";
  revision?: string;
  serverId?: string;
  executable?: string;
  localResidentBytes?: number;
}
export interface CompanionAuthAuthority { signal: AbortSignal; assertCurrent(): void }
export interface CompanionAuthSnapshot {
  id: string;
  provider: CompanionAuthProvider;
  state: "starting" | "waiting" | "complete" | "cancelled" | "error";
  message: string;
  authUrl?: string;
  verificationUrl?: string;
  userCode?: string;
  callbackRequired?: boolean;
  status?: CliModelAuthStatus | McpOAuthStatus;
}
export interface CompanionAuthenticationHost {
  cli: Pick<CliModelClient, "login" | "status">;
  google: Pick<McpClientService, "beginCompanionGoogleWorkspaceRelay" | "companionGoogleWorkspaceRelayStatus" |
    "completeCompanionGoogleWorkspaceRelay" | "cancelCompanionGoogleWorkspaceRelay" |
    "beginCompanionMcpOAuthRelay" | "companionMcpOAuthRelayStatus" | "completeCompanionMcpOAuthRelay" | "cancelCompanionMcpOAuthRelay">;
}
interface Session {
  request: CompanionAuthRequest;
  authority: CompanionAuthAuthority;
  controller: AbortController;
  snapshot: CompanionAuthSnapshot;
  flowId?: string;
  submitCode?: (code: string) => Promise<void>;
  timer?: NodeJS.Timeout;
  removeLifetime(): void;
}
const pending = (session: Session) => ["starting", "waiting"].includes(session.snapshot.state);

/** An owned authentication job, never a model run or a generic process gateway.
 * Start is called only after source-bound installation review. The lifetime is
 * the pairing's lifetime, not the short HTTP request that started the job. */
export class CompanionAuthentication {
  private readonly sessions = new Map<string, Session>();
  constructor(private readonly host: CompanionAuthenticationHost) {}

  start(request: CompanionAuthRequest, authority: CompanionAuthAuthority): CompanionAuthSnapshot {
    authority.signal.throwIfAborted(); authority.assertCurrent();
    if (!["codex-cli", "claude-cli", "google-workspace", "mcp-oauth"].includes(request.provider) ||
        !request.brainId || !request.deviceId || request.method !== undefined && !["device", "browser"].includes(request.method))
      throw new Error("Choose the existing Google Workspace, Codex or Claude sign-in service.");
    if (["google-workspace", "mcp-oauth"].includes(request.provider) && !/^[a-f0-9]{64}$/.test(request.revision ?? ""))
      throw new Error("Refresh the configured connection source before signing in.");
    if (request.provider === "mcp-oauth" && (!request.serverId || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(request.serverId)))
      throw new Error("Choose the current enabled MCP connection.");
    if (request.provider === "claude-cli" && request.method === "device") throw new Error("Claude uses its official browser sign-in.");
    if ([...this.sessions.values()].some(row => row.request.provider === request.provider && row.request.serverId === request.serverId && pending(row)))
      throw new Error("This provider already has a pending companion sign-in.");
    for (const [id, row] of this.sessions) if (!pending(row) && this.sessions.size >= 128) this.sessions.delete(id);
    if (this.sessions.size >= 128) throw new Error("Too many companion authentication sessions.");
    const id = randomUUID(), controller = new AbortController();
    const session: Session = { request: { ...request }, authority, controller,
      snapshot: { id, provider: request.provider, state: "starting", message: "Starting the provider-owned sign-in." }, removeLifetime() {} };
    const retire = () => this.stop(session, "The companion pairing ended.");
    authority.signal.addEventListener("abort", retire, { once: true });
    session.removeLifetime = () => authority.signal.removeEventListener("abort", retire);
    session.timer = setTimeout(() => this.stop(session, "Sign-in expired. Start a new reviewed request."), 10 * 60_000);
    session.timer.unref?.();
    this.sessions.set(id, session);
    if (authority.signal.aborted) retire();
    else void this.begin(session).catch(() => {
      if (pending(session)) this.finish(session, "error", "Provider sign-in did not complete. Check the installed provider and retry.");
    });
    return structuredClone(session.snapshot);
  }

  private assert(session: Session): void {
    session.authority.signal.throwIfAborted(); session.authority.assertCurrent(); session.controller.signal.throwIfAborted();
  }
  private owned(id: string, brainId: string, deviceId: string): Session {
    const session = this.sessions.get(id);
    if (!session || session.request.brainId !== brainId || session.request.deviceId !== deviceId)
      throw new Error("This sign-in does not belong to the current paired device and brain.");
    session.authority.signal.throwIfAborted(); session.authority.assertCurrent();
    return session;
  }
  private finish(session: Session, state: CompanionAuthSnapshot["state"], message: string): void {
    session.snapshot = { id: session.snapshot.id, provider: session.request.provider, state, message,
      ...(session.snapshot.status ? { status: session.snapshot.status } : {}) };
    if (session.timer) clearTimeout(session.timer);
    session.removeLifetime();
  }
  private stop(session: Session, message: string): void {
    if (!pending(session)) return;
    this.finish(session, "cancelled", message);
    session.controller.abort(new Error("Companion sign-in cancelled."));
    if (session.flowId) {
      try {
        if (session.request.provider === "mcp-oauth") this.host.google.cancelCompanionMcpOAuthRelay(session.request.serverId!, session.flowId);
        else this.host.google.cancelCompanionGoogleWorkspaceRelay(session.flowId);
      } catch { /* The owned pairing/process lifetime is already aborted. */ }
    }
  }
  private progress(session: Session, progress: CliModelLoginProgress): void {
    this.assert(session);
    const provider = session.request.provider;
    const safeUrl = (value: string | undefined) => {
      if (!value) return undefined;
      const url = new URL(value);
      const hosts = provider === "codex-cli" ? ["chatgpt.com", "auth.openai.com", "auth0.openai.com"]
        : ["claude.ai", "console.anthropic.com", "platform.claude.com", "auth.anthropic.com"];
      if (url.protocol !== "https:" || url.username || url.password || !hosts.includes(url.hostname))
        throw new Error("The CLI did not supply an official authentication address.");
      return url.href;
    };
    session.snapshot = { ...session.snapshot, state: progress.state === "starting" ? "starting" : "waiting",
      message: progress.state === "starting" ? "Starting official CLI sign-in." : "Complete sign-in using the official provider link.",
      ...(progress.authUrl ? { authUrl: safeUrl(progress.authUrl) } : {}),
      ...(progress.verificationUrl ? { verificationUrl: safeUrl(progress.verificationUrl) } : {}),
      ...(progress.userCode && /^[A-Za-z0-9 -]{1,128}$/.test(progress.userCode) ? { userCode: progress.userCode } : {}) };
    if (provider === "claude-cli" && session.submitCode) session.snapshot.callbackRequired = true;
  }
  private async begin(session: Session): Promise<void> {
    this.assert(session);
    const request = session.request;
    if (request.provider === "google-workspace" || request.provider === "mcp-oauth") {
      const authority = {
        signal: AbortSignal.any([session.authority.signal, session.controller.signal]), assertCurrent: () => this.assert(session)
      };
      const onUrl = (url: string) => {
        this.assert(session);
        const official = new URL(url);
        if (official.protocol !== "https:" || request.provider === "google-workspace" && official.hostname !== "accounts.google.com" || official.username || official.password)
          throw new Error("The provider did not return a validated consent address.");
        if ([...official.searchParams.keys()].some(key => /^(?:access[_-]?token|refresh[_-]?token|api[_-]?key|password|client[_-]?secret)$/i.test(key)))
          throw new Error("The provider consent address contains credential material and cannot be relayed.");
        session.snapshot = { ...session.snapshot, state: "waiting", message: "Open provider consent. If the final localhost page cannot load on this device, paste its complete address below.",
          authUrl: official.href, callbackRequired: true };
      };
      const status = request.provider === "google-workspace"
        ? await this.host.google.beginCompanionGoogleWorkspaceRelay(request.brainId, request.revision!, authority, onUrl)
        : await this.host.google.beginCompanionMcpOAuthRelay(request.brainId, request.serverId!, request.revision!, authority, onUrl);
      this.assert(session);
      if (!status.flowId) throw new Error("Google did not identify the pending consent flow.");
      session.flowId = status.flowId;
      return;
    }
    const status = await this.host.cli.login({ provider: request.provider,
      method: request.method ?? (request.provider === "codex-cli" ? "device" : "browser"),
      executable: request.executable, localResidentBytes: request.localResidentBytes }, progress => this.progress(session, progress),
      AbortSignal.any([session.authority.signal, session.controller.signal]), submit => {
        this.assert(session); session.submitCode = submit; session.snapshot.callbackRequired = true;
      });
    this.assert(session);
    session.snapshot.status = status;
    this.finish(session, "complete", "The installed CLI confirmed sign-in. Credentials remain owned by the CLI.");
  }

  async status(id: string, brainId: string, deviceId: string): Promise<CompanionAuthSnapshot> {
    const session = this.owned(id, brainId, deviceId);
    if (pending(session) && session.flowId) {
      try {
        const status = session.request.provider === "mcp-oauth"
          ? await this.host.google.companionMcpOAuthRelayStatus(session.request.serverId!, session.flowId)
          : await this.host.google.companionGoogleWorkspaceRelayStatus(session.flowId);
        this.assert(session);
        if (status.state === "authorized") {
          session.snapshot.status = status; this.finish(session, "complete", "Provider sign-in completed. Tool permissions are unchanged.");
        } else if (status.state === "error" || status.state === "required" || status.state === "none")
          this.finish(session, "error", "Provider sign-in was declined, cancelled or expired.");
      } catch { if (pending(session)) this.stop(session, "Provider sign-in is no longer current."); }
    }
    session.authority.signal.throwIfAborted(); session.authority.assertCurrent();
    return structuredClone(session.snapshot);
  }
  cancel(id: string, brainId: string, deviceId: string): CompanionAuthSnapshot {
    const session = this.owned(id, brainId, deviceId); this.stop(session, "Sign-in cancelled.");
    return structuredClone(session.snapshot);
  }
  async complete(id: string, brainId: string, deviceId: string, callbackUrl: string): Promise<CompanionAuthSnapshot> {
    const session = this.owned(id, brainId, deviceId); this.assert(session);
    if (session.request.provider === "claude-cli" && session.submitCode && pending(session)) {
      await session.submitCode(callbackUrl);
      delete session.submitCode; session.snapshot.callbackRequired = false;
      session.snapshot.message = "Claude is verifying its authorization code.";
      return structuredClone(session.snapshot);
    }
    if (!["google-workspace", "mcp-oauth"].includes(session.request.provider) || !session.flowId || !pending(session))
      throw new Error("There is no current callback relay for this request.");
    if (session.request.provider === "mcp-oauth") await this.host.google.completeCompanionMcpOAuthRelay(session.request.serverId!, session.flowId, callbackUrl);
    else await this.host.google.completeCompanionGoogleWorkspaceRelay(session.flowId, callbackUrl);
    return this.status(id, brainId, deviceId);
  }
  dispose(): void { for (const session of this.sessions.values()) this.stop(session, "Studio stopped this sign-in."); this.sessions.clear(); }
}
