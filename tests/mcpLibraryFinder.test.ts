import { describe, expect, it } from "vitest";
import { findMcpLibrary } from "../src/main/mcpLibraryFinder";
import type { McpLibraryEntry } from "../src/shared/mcpLibrary";

function entry(id: string, label: string, description: string): McpLibraryEntry {
  return { id, label, description, source: "official", registryNames: [], transport: "http", packages: [], canStage: false };
}

function promptData(prompt: string): { query: string; candidates?: Array<{ id: string; label: string; description: string }> } {
  return JSON.parse(prompt.slice(prompt.lastIndexOf("\n") + 1));
}

describe("MCP Library helper model finder", () => {
  it("ranks a bounded, deterministic shortlist and returns the original selected catalog row", async () => {
    const exact = entry("best", "Invoice ledger", "Search business invoices.");
    const matches = Array.from({ length: 80 }, (_, index) => entry(`match-${index}`, `Vendor ${index}`, "Invoices and reports."));
    const filler = entry("irrelevant", "Calendars", "List calendar events.");
    async function search(catalog: McpLibraryEntry[]) {
      let ids: string[] = [];
      const result = await findMcpLibrary("invoice ledger", catalog, async (prompt, signal) => {
        expect(signal.aborted).toBe(false);
        const { query, candidates } = promptData(prompt);
        expect(query).toBe("invoice ledger");
        ids = candidates!.map(row => row.id);
        return '{"suggestions":[{"id":"best","reason":"Searches business invoices."}]}';
      });
      expect(result.suggestions).toEqual([{ entry: exact, reason: "Searches business invoices." }]);
      expect(result.suggestions[0]?.entry).toBe(exact);
      return ids;
    }
    const first = await search([filler, ...matches, exact]);
    expect(first[0]).toBe("best");
    expect(first).not.toContain("irrelevant");
    expect(first.length).toBeLessThanOrEqual(24);
    expect(await search([exact, ...matches.reverse(), filler])).toEqual(first);
  });

  it("sends only cleaned, short public fields of candidates", async () => {
    const candidate = { ...entry("archive", "Archives", "Find <b>old records</b>.\u0000 https://example.net/private-token " + "a".repeat(1_000) + " hidden-tail"),
      url: "https://service.example/setup", documentationUrl: "https://docs.example/page", review: "internal-review-note",
      registryNames: ["long-registry-alias"], packages: ["package-private-value"], command: "dangerous-cli-invocation",
      headers: { Authorization: "missing-auth-token" } };
    await findMcpLibrary("archives", [candidate], async prompt => {
      const row = promptData(prompt).candidates![0];
      if (!row) throw new Error("Expected a projected candidate");
      expect(Object.keys(row)).toEqual(["id", "label", "description"]);
      expect(row.description).toContain("Find old records.");
      expect(row.description.length).toBeLessThanOrEqual(256);
      for (const baggage of ["http", "\\u0000", "hidden-tail", "internal-review-note", "long-registry-alias", "package-private-value", "dangerous-cli-invocation", "missing-auth-token"]) {
        expect(prompt).not.toContain(baggage);
      }
      return '{"suggestions":[]}';
    });
  });

  it("uses bounded model intent to recover a lexical miss before reranking actual catalog rows", async () => {
    const logs = entry("observability", "Observability", "Search organization logs.");
    const gear = entry("releases", "Releases", "Read package changelogs.");
    let calls = 0;
    const result = await findMcpLibrary("trace failures", [logs, gear], async prompt => {
      const data = promptData(prompt); calls++;
      if (calls === 1) {
        expect(data).toEqual({ query: "trace failures" });
        return '{"terms":["logs"]}';
      }
      expect(data.candidates?.map(row => row.id)).toEqual(["observability"]);
      return '```json\n{"suggestions":[{"id":"observability","reason":"Looks up organization logs."}]}\n```';
    });
    expect(calls).toBe(2);
    expect(result.suggestions[0]?.entry).toBe(logs);
  });

  it("still considers expanded intent when the catalog has a weak single-word description hit", async () => {
    const monitor = entry("monitoring", "Monitoring", "Track the availability of web endpoints.");
    const noisy = entry("compliance", "Compliance", "Review audit events.");
    const result = await findMcpLibrary("audit uptime", [monitor, noisy], async prompt => {
      const { candidates } = promptData(prompt);
      if (!candidates) return '{"terms":["monitoring","availability"]}';
      expect(candidates.map(row => row.id)).toEqual(["monitoring", "compliance"]);
      return '{"suggestions":[{"id":"monitoring","reason":"Tracks availability of web endpoints."}]}';
    });
    expect(result.suggestions[0]?.entry).toBe(monitor);
  });

  it("can rank a weak lexical match when optional intent was malformed", async () => {
    const noisy = entry("compliance", "Compliance", "Review audit events.");
    const requests: string[] = [];
    await expect(findMcpLibrary("audit uptime", [noisy], async prompt => {
      const { candidates } = promptData(prompt);
      requests.push(candidates ? "rank" : "expand");
      return candidates ? '{"suggestions":[]}' : '{"terms":["not valid !!!"]}';
    })).resolves.toEqual({ suggestions: [] });
    expect(requests).toEqual(["expand", "rank"]);
  });

  it.each([
    ['{"suggestions":[{"id":"other","reason":"Invented match"}]}'],
    ['{"suggestions":[{"id":"archive","reason":"Good"},{"id":"archive","reason":"Duplicate"}]}'],
    ['{"suggestions":[{"id":"archive","reason":"Good","command":"surprise"}]}'],
    ['{"suggestions":[{"id":"archive","reason":""}]}'],
    ['not a JSON recommendation'],
  ])("rejects untrusted model recommendation %s", async output => {
    const rows = [entry("archive", "Archives", "Find old records."), entry("other", "Calendar", "Read upcoming events.")];
    await expect(findMcpLibrary("archives", rows, async () => output)).rejects.toThrow(/invalid.*recommendation/i);
  });

  it("reports unavailability instead of substituting a lexical result", async () => {
    const rows = [entry("archive", "Archives", "Find old records.")];
    await expect(findMcpLibrary("archives", rows, async () => { throw new Error("No app-wide helper model is enabled."); }))
      .rejects.toThrow("No app-wide helper model is enabled.");
  });

  it("does not contact a helper for empty or out-of-budget queries", async () => {
    const rows = [entry("archive", "Archive", "Find old records.")];
    const ask = async () => { throw new Error("Unexpected helper call"); };
    for (const query of [" \t", "x".repeat(4_096)]) {
      await expect(findMcpLibrary(query, rows, ask)).rejects.toThrow(/search query/i);
    }
  });
});
