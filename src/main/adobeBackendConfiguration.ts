import { constants, type BigIntStats } from "node:fs";
import { lstat, open, realpath } from "node:fs/promises";
import { isAbsolute, resolve } from "node:path";
import type { AdobeDocumentConnection, AdobeDocumentConnectionSave } from "../shared/adobeDocuments";
import type { CreativeCloudAccountAvailability, CreativeCloudClientSave } from "../shared/creativeCloud";
import type { AdobeDocumentService } from "./adobeDocumentService";
import type { CreativeCloudService } from "./creativeCloudService";

type PdfConfiguration = Omit<AdobeDocumentConnectionSave, "expectedRevision">;
type CloudConfiguration = Omit<CreativeCloudClientSave, "expectedRevision">;
interface BackendDocument { format: "omni-adobe-backend"; version: 1; creativeCloud: CloudConfiguration[]; pdfServices: PdfConfiguration[] }
const MAX_BYTES = 1024 * 1024, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
class AdobeBackendConfigurationError extends Error { constructor(message: string) { super(message); this.name = "AdobeBackendConfigurationError"; } }
const invalid = (): never => { throw new AdobeBackendConfigurationError("Adobe backend configuration has unsupported or invalid fields."); };
const record = (value: unknown): Record<string, unknown> => !value || typeof value !== "object" || Array.isArray(value) ? invalid() : value as Record<string, unknown>;
const fields = (value: Record<string, unknown>, names: string[]): void => { if (Object.keys(value).some(name => !names.includes(name))) invalid(); };
const text = (value: unknown): string => typeof value === "string" && value.trim() && value.length <= 4096 && !/[\r\n\0]/.test(value) ? value.trim() : invalid();
const id = (value: unknown): string => typeof value === "string" && ID.test(value) ? value : invalid();
const bool = (value: unknown): boolean => typeof value === "boolean" ? value : invalid();
const consent = (value: unknown): true => value === true ? true : invalid();
function cloud(value: unknown): CloudConfiguration {
  const row = record(value); fields(row, ["id", "label", "clientId", "redirectUri", "authentication", "clientSecret", "enabled", "offlineAccess", "eligibleClientConfirmed", "retainedResultsAccepted"]);
  if (row.authentication !== "native-pkce" && row.authentication !== "web-app") invalid();
  let redirect: URL; try { redirect = new URL(text(row.redirectUri)); } catch { return invalid(); }
  if (redirect.protocol !== "https:" || redirect.username || redirect.password || redirect.search || redirect.hash || redirect.pathname === "/") invalid();
  if (row.authentication === "native-pkce" && row.clientSecret !== undefined && row.clientSecret !== null) invalid();
  return { id: id(row.id), label: text(row.label), clientId: text(row.clientId), redirectUri: redirect.href, authentication: row.authentication as CloudConfiguration["authentication"],
    ...(row.clientSecret !== undefined ? { clientSecret: row.clientSecret === null ? null : text(row.clientSecret) } : {}), enabled: bool(row.enabled), offlineAccess: bool(row.offlineAccess),
    eligibleClientConfirmed: consent(row.eligibleClientConfirmed), retainedResultsAccepted: consent(row.retainedResultsAccepted) };
}
function pdf(value: unknown): PdfConfiguration {
  const row = record(value); fields(row, ["id", "label", "provider", "region", "enabled", "cloudProcessingAccepted", "retainedResultsAccepted", "credentials", "requestTimeoutMs"]);
  if (row.provider !== "adobe-pdf-services" || row.region !== "us" && row.region !== "eu") invalid();
  if (row.requestTimeoutMs !== undefined && (!Number.isSafeInteger(row.requestTimeoutMs) || Number(row.requestTimeoutMs) < 1 || Number(row.requestTimeoutMs) > 2147483647)) invalid();
  let credentials: PdfConfiguration["credentials"];
  if (row.credentials === null) credentials = null;
  else if (row.credentials !== undefined) { const secret = record(row.credentials); fields(secret, ["clientId", "clientSecret"]); credentials = { clientId: text(secret.clientId), clientSecret: text(secret.clientSecret) }; }
  return { id: id(row.id), label: text(row.label), provider: "adobe-pdf-services", region: row.region as "us" | "eu", enabled: bool(row.enabled),
    cloudProcessingAccepted: consent(row.cloudProcessingAccepted), retainedResultsAccepted: consent(row.retainedResultsAccepted),
    ...(credentials !== undefined ? { credentials } : {}), ...(row.requestTimeoutMs !== undefined ? { requestTimeoutMs: Number(row.requestTimeoutMs) } : {}) };
}
function document(value: unknown): BackendDocument {
  const row = record(value); fields(row, ["format", "version", "creativeCloud", "pdfServices"]);
  if (row.format !== "omni-adobe-backend" || row.version !== 1) invalid();
  const profiles = <T extends { id: string }>(value: unknown, parse: (input: unknown) => T): T[] => {
    if (value === undefined) return []; if (!Array.isArray(value) || value.length > 64) return invalid(); const result = value.map(parse);
    if (new Set(result.map(profile => profile.id)).size !== result.length) invalid(); return result;
  };
  return { format: "omni-adobe-backend", version: 1, creativeCloud: profiles(row.creativeCloud, cloud), pdfServices: profiles(row.pdfServices, pdf) };
}
const fence = (info: BigIntStats): string => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs, info.mode, info.uid].join(":");
async function readConfiguration(path: string, optional: boolean): Promise<BackendDocument | undefined> {
  if (!isAbsolute(path)) throw new AdobeBackendConfigurationError("Adobe backend configuration path must be absolute.");
  let before: BigIntStats;
  try { before = await lstat(path, { bigint: true }); }
  catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT" && optional) return undefined; throw new AdobeBackendConfigurationError("Adobe backend configuration file is unavailable."); }
  if (!before.isFile() || before.isSymbolicLink() || before.size < 1n || before.size > BigInt(MAX_BYTES) || resolve(await realpath(path)) !== resolve(path))
    throw new AdobeBackendConfigurationError("Adobe backend configuration must be a bounded regular file without symbolic links.");
  if (process.platform !== "win32" && ((Number(before.mode) & 0o077) !== 0 || typeof process.getuid === "function" && before.uid !== BigInt(process.getuid())))
    throw new AdobeBackendConfigurationError("Adobe backend configuration must be private to the current OS user (mode 600).");
  const handle = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    if (fence(await handle.stat({ bigint: true })) !== fence(before)) throw new AdobeBackendConfigurationError("Adobe backend configuration changed while opening.");
    const bytes = Buffer.alloc(Number(before.size) + 1); let position = 0;
    while (position < bytes.length) { const part = await handle.read(bytes, position, bytes.length - position, position); if (!part.bytesRead) break; position += part.bytesRead; }
    if (position !== Number(before.size) || fence(await handle.stat({ bigint: true })) !== fence(before) || fence(await lstat(path, { bigint: true })) !== fence(before))
      throw new AdobeBackendConfigurationError("Adobe backend configuration changed while reading.");
    let parsed: unknown;
    try { parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(0, position))); }
    catch { throw new AdobeBackendConfigurationError("Adobe backend configuration is invalid JSON."); }
    return document(parsed);
  } finally { await handle.close(); }
}

export interface AdobeBackendConfigurationOptions {
  defaultPath: string;
  /** Optional explicit absolute OMNI_ADOBE_BACKEND_CONFIG path. No renderer input. */
  explicitPath?: string;
  pdfService: Pick<AdobeDocumentService, "initialize" | "configureBackendConnections" | "listConnections">;
  creativeCloudService: Pick<CreativeCloudService, "initialize" | "configureBackendClients" | "listClients">;
}
/** Startup-only private backend setup. No watcher, OAuth or provider I/O. */
export class AdobeBackendConfiguration {
  private pending?: Promise<void>;
  private readonly cloudIds = new Set<string>();
  private readonly pdfIds = new Set<string>();
  constructor(private readonly options: AdobeBackendConfigurationOptions) {}
  initialize(): Promise<void> {
    return this.pending ??= this.load().catch(error => {
      if (error instanceof AdobeBackendConfigurationError) throw error;
      throw new AdobeBackendConfigurationError("Adobe backend configuration could not be applied. Check its private file and device storage.");
    });
  }
  private async load(): Promise<void> {
    await Promise.all([this.options.pdfService.initialize(), this.options.creativeCloudService.initialize()]);
    const configuration = await readConfiguration(this.options.explicitPath ?? this.options.defaultPath, this.options.explicitPath === undefined);
    if (!configuration) return;
    // Fully validate both lists before applying any configuration or credential.
    await this.options.creativeCloudService.configureBackendClients(configuration.creativeCloud);
    await this.options.pdfService.configureBackendConnections(configuration.pdfServices);
    for (const value of configuration.creativeCloud) if (value.enabled) this.cloudIds.add(value.id);
    for (const value of configuration.pdfServices) if (value.enabled) this.pdfIds.add(value.id);
  }
  async availability(): Promise<CreativeCloudAccountAvailability> {
    try {
      await this.initialize();
      const [clients, pdf] = await Promise.all([this.options.creativeCloudService.listClients(), this.options.pdfService.listConnections()]);
      const accounts = clients.filter(client => this.cloudIds.has(client.id) && client.enabled && (client.authentication === "native-pkce" || client.clientSecretConfigured))
        .map(client => ({ id: client.id, revision: client.revision, label: client.label, account: client.account }));
      return { configured: accounts.length > 0, pdfConfigured: pdf.some(connection => this.pdfIds.has(connection.id) && connection.enabled && connection.credentialConfigured), accounts };
    } catch { return { configured: false, pdfConfigured: false, accounts: [] }; }
  }
  async pdfConnections(): Promise<AdobeDocumentConnection[]> {
    try { await this.initialize(); return (await this.options.pdfService.listConnections()).filter(connection => this.pdfIds.has(connection.id) && connection.enabled && connection.credentialConfigured); }
    catch { return []; }
  }
  async require(provider: "creative-cloud" | "pdf-services"): Promise<void> {
    await this.initialize(); const availability = await this.availability();
    if (!(provider === "creative-cloud" ? availability.configured : availability.pdfConfigured)) throw new AdobeBackendConfigurationError("Adobe connection is not configured in this backend.");
  }
}
