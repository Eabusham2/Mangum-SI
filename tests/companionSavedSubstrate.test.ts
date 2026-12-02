import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "@playwright/test";
import { expect, it } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import { DEFAULT_CONFIG, type BrainDocument, type BrainSummary } from "../src/shared/types";
import type { WholeBrainInspectionPage, WholeBrainInspectionQuery } from "../src/shared/wholeBrainInspection";
import type { CortexModule } from "../src/shared/cortexInspection";

it("browses exact saved assembly members and their synapses without exposing private source metadata", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-substrate-"));
  const brain = { id: "saved-fixture", name: "Saved fixture", readiness: { state: "ready" }, config: DEFAULT_CONFIG, messages: [] } as unknown as BrainDocument;
  const mini = { ...brain, id: "mini-fixture", name: "Mini fixture", config: { ...DEFAULT_CONFIG, architectureChoice: "mini" } } as BrainDocument;
  const calls: WholeBrainInspectionQuery[] = [];
  let changeSnapshot = false;
  let pausePathway: (() => Promise<void>) | undefined;
  const neuron = { id: "n-1", label: "Stored alpha", region: "semantic", activation: 0.4,
    importance: 0.2, uncertainty: 0.1, exposures: 5, aliases: ["private-raw-alias"] };
  const second = { ...neuron, id: "n-2", label: "Stored beta", region: "language" };
  const assembly = { id: "a-1", label: "Saved outline", region: "assembly" as const, neuronIds: ["n-1", "n-2"],
    childAssemblyIds: [], kind: "topic", source: "fixture", confidence: 0.8, importance: 0.2, rehearsals: 0,
    sourceLabel: "private-vault-path", retainsSourceText: true };
  const link = { id: "s-1", sourceId: "n-1", targetId: "n-2", kind: "learned", effectiveWeight: -1 as const,
    connectionStrength: 3, resistance: 4, effectiveContribution: -0.25, eligibility: 0,
    plasticity: 0.5, stability: 1, uses: 3, originalSourceId: "private-source-identity" };
  const stored: CortexModule = { id: "stored-module", module: "native.module", field: "weight", role: "core", group: "fixture",
    rows: 2, columns: 4, packedColumns: 1, packedBytes: 2, logicalShape: [2, 4], logicalParameters: 8,
    layout: "packed", shapeEvidence: "fixture", activationObserved: false, activation: null, nativeOwnerId: "private-native-owner" };
  const gateway = new MobileGateway({ root,
    list: async () => [brain, mini].map(row => ({ id: row.id, name: row.name } as BrainSummary)),
    get: async id => { if (id === mini.id) return mini; if (id !== brain.id) throw new Error("missing"); return brain; } },
    { ingestPaths: async () => { throw new Error("map cannot train"); },
      queryWholeBrain: async (id, query) => {
        calls.push(query!);
        const facet = query?.substrate;
        if (facet?.sourceRegion && pausePathway) await pausePathway();
        const page: WholeBrainInspectionPage = { format: "omni-whole-brain-inspection", version: 1, brainId: id,
          entity: query?.entity ?? "catalog", scope: { id: "root", sourceBrainId: id, nativeRegionPath: [] }, records: [], anchors: [],
          snapshot: { brainId: id, metadataSha256: (changeSnapshot && (facet || query?.cursor) ? "1" : "0").repeat(64), coreGeneration: "core", substrateGeneration: "saved",
            attentionOverlaySha256: "0".repeat(64), connectedDescriptorSha256: null, connectedGraphStatesSha256: null, catalogSha256: null },
          catalog: { available: true, reason: "", records: 3, shards: 1 }, nextCursor: null, hasMore: false, cortex: null, substrate: null,
          evidence: { topology: "registered-ownership-and-explicit-regional-bridges", semanticAxisMapping: false,
            tokenNeuronEquivalence: false, liveActivityJoined: false, snapshotConsistent: true, unavailable: [] } };
        if (!facet) {
          if (query?.entity === "catalog") page.records = [{
            kind: "region", id: "region-a", label: "Saved visual region", parentRegionId: null,
            regionKind: "registered-role", lineage: { nativeConnectedRegionPath: ["private-native-path"] },
            evidence: "actual-trainable-role-reference"
          }];
          if (query?.cortex) {
            const entity = query.cortex.entity ?? "modules";
            const next = entity === "modules" && !query.cursor;
            const module = query.cursor === "private-native-module-page-2" ? { ...stored, id: "stored-module-two" } : stored;
            if (next) { page.nextCursor = "private-native-module-page-2"; page.hasMore = true; }
            page.cortex = { brainId: id, revision: "fixture", source: "committed-packed-native-cortex", entity,
              total: 2, offset: query.cursor ? 1 : 0, returned: 1, hasMore: next, nextCursor: page.nextCursor,
              records: entity === "modules" ? [module] : [{ moduleId: stored.id, sourceAxis: "tensor-column", sourceIndex: 1,
                targetAxis: "tensor-row", targetIndex: query.cortex.row ?? 0, semanticExplanationVerified: false,
                relationship: "fixture", value: -1 }],
              selectedModule: entity === "modules" ? null : stored, groups: ["fixture"], moduleCount: 1, packedBytes: 2,
              logicalParameters: 8, logicalInventoryComplete: true, activity: { observed: false, reason: "saved" },
              integrity: { generationManifestVerified: true, selectedTernaryCodesValidated: true, wholeRolePayloadScanned: false },
              relationships: { kind: "computational-dependencies-not-semantic-explanation", ideaInputs: [], tokenInputs: [] } };
          }
          return page;
        }
        if (facet.entity === "overview") {
          const region = (label: string) => ({ id: label + "-count", label, kind: "region" as const, region: label,
            count: 4, activeCount: 0, meanActivation: 0, maxActivation: 0, effectiveWeights: { negative: 0, zero: 0, positive: 0 } });
          const activationBands = facet.zoom === 0.5;
          page.substrate = { brainId: id, queriedAt: new Date(0).toISOString(), revision: "fixture", entity: "overview",
            zoom: facet.zoom ?? 0, totals: { neurons: 8, assemblies: 1, synapses: 1 }, matched: activationBands ? 1 : 2,
            hasMore: false, neurons: [], assemblies: [], synapses: [],
            clusters: activationBands ? [{ ...region("semantic"), id: "semantic-medium", label: "Semantic activity",
              kind: "activation-band", activationBand: "medium", count: 1, activeCount: 1, meanActivation: 0.4, maxActivation: 0.4 }]
            : [region("semantic"), { ...region("semantic"), id: "learned-route", label: "Language route", kind: "pathway",
              sourceRegion: "semantic", targetRegion: "language", count: 2, effectiveWeights: { negative: 1, zero: 0, positive: 1 } }],
            clusterAnchors: [region(activationBands ? "semantic" : "language")] };
          return page;
        }
        if (facet.activationBand) {
          page.substrate = { brainId: id, queriedAt: new Date(0).toISOString(), revision: "fixture", entity: "neurons",
            zoom: 1, totals: { neurons: 8, assemblies: 1, synapses: 1 }, matched: 1, hasMore: false, clusters: [],
            activationBand: facet.activationBand === "quiet" ? "medium" : facet.activationBand,
            neurons: [neuron], assemblies: [], synapses: [] };
          return page;
        }
        if (facet.entity === "neurons" && facet.region) {
          const neurons = facet.region === "empty" ? [] : facet.region === "language" ? [second] : [neuron];
          page.substrate = { brainId: id, queriedAt: new Date(0).toISOString(), revision: "fixture", entity: "neurons",
            zoom: 1, totals: { neurons: 8, assemblies: 1, synapses: 1 }, matched: neurons.length,
            hasMore: false, clusters: [], neurons, assemblies: [], synapses: [] };
          return page;
        }
        const pathway = !!facet.sourceRegion;
        if (query?.cursor && (pathway ? query.cursor !== "private-pathway-worker-cursor" : facet.membersOf !== "a-1"))
          throw new Error("private-vault-path in mismatched cursor");
        const membership = !!facet.membersOf;
        const offset = query?.cursor ? 1 : 0;
        const contacts = facet.entity === "synapses";
        if (membership && !offset) { page.nextCursor = "next-saved-member"; page.hasMore = true; }
        if (pathway && !offset) { page.nextCursor = "private-pathway-worker-cursor"; page.hasMore = true; }
        page.substrate = { brainId: id, queriedAt: new Date(0).toISOString(), revision: "fixture",
          entity: facet.entity ?? "overview", zoom: 1, totals: { neurons: 2, assemblies: 1, synapses: 1 }, hasMore: page.hasMore,
          matched: membership ? 2 : 1, clusters: [], neurons: facet.entity === "neurons" || contacts || membership ? [neuron, second] : [],
          assemblies: facet.entity === "assemblies" ? [assembly] : [],
          synapses: contacts ? [{ ...link, ...(pathway && offset ? { id: "s-2", effectiveWeight: 1 as const, effectiveContribution: 0.25 } : {}),
            ...(facet.connectedTo === "n-1" || facet.sourceRegion ? {} : { sourceId: "not-that-node" }) }] : [],
          ...(facet.sourceRegion ? { pathwayFilter: { sourceRegion: "semantic",
            targetRegion: facet.targetRegion === "semantic" ? "semantic" : "language" } } : {}),
          ...(membership ? { membershipPage: { assemblyId: "a-1", offset, total: 2, returned: 1, members: [
            { assemblyId: "a-1", memberKind: "neuron", ordinal: offset, memberId: offset ? "n-2" : "n-1" }
          ] } } : {}) };
        return page;
      } }, Object.assign(new EventEmitter(), { cancel: () => 0, sendMobileTurn: async () => { throw new Error("no live brain"); } }));
  try {
    const pairing = await gateway.startPairing({ allowLan: false }), base = "http://127.0.0.1:" + pairing.port;
    const paired = await (await fetch(base + "/v1/pair", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: pairing.code, deviceName: "Map fixture" }) })).json();
    const get = (query: string, id = brain.id) => fetch(base + "/v1/brains/" + id + "/map?" + query,
      { headers: { authorization: "Bearer " + paired.token } });
    expect(await (await get("view=assemblies")).json()).toMatchObject({ available: true, records: [
      { kind: "assembly", id: "a-1", label: "Saved outline" }
    ] });
    const members = await (await get("view=assembly-members&subjectId=a-1")).json();
    expect(members).toMatchObject({ subjectId: "a-1", nextCursor: "next-saved-member",
      records: [{ kind: "neuron", targetId: "n-1", label: "Stored alpha" }],
      graph: { kind: "assembly", nodes: [{ id: "a-1" }, { id: "n-1", label: "Stored alpha", action: "synapses" }],
        edges: [{ source: "a-1", target: "n-1", kind: "contains", recordId: "neuron:0" }] }
    });
    expect(JSON.stringify(members)).not.toMatch(/private-raw-alias|private-vault-path/);
    expect(await (await get("view=assembly-members&subjectId=a-1&cursor=next-saved-member")).json())
      .toMatchObject({ nextCursor: null, records: [{ kind: "neuron", targetId: "n-2" }] });
    expect(calls.at(-1)).toEqual({ entity: "substrate", substrate: { entity: "assemblies", zoom: 1, membersOf: "a-1" },
      pageSize: 32, cursor: "next-saved-member" });
    expect((await get("view=assembly-members&subjectId=wrong&cursor=next-saved-member")).status).toBe(409);
    const links = await (await get("view=synapses&subjectId=n-1")).json();
    expect(links).toMatchObject({ subjectId: "n-1",
      records: [{ kind: "synapse", label: "Stored alpha → Stored beta", detail: "Sign −1 · strength 3 · resistance 4 · contribution -0.25 · eligibility 0 · plasticity 0.5 · stability 1 · uses 3" }],
      graph: { kind: "synapses", nodes: [{ id: "n-1", label: "Stored alpha" }, { id: "n-2", label: "Stored beta", action: "synapses" }],
        edges: [{ source: "n-1", target: "n-2", kind: "contact", recordId: "s-1" }] }
    });
    expect(JSON.stringify(links)).not.toContain("private-source-identity");
    expect((await get("view=synapses&subjectId=wrong")).status).toBe(409);
    expect((await get("view=neurons&subjectId=n-1")).status).toBe(400);
    const breakdown = await (await get("view=aggregates")).json();
    expect(breakdown).toMatchObject({
      graph: { kind: "aggregates", nodes: [{ id: "semantic-count", label: "semantic", action: "region-neurons", targetId: "semantic" },
        { id: "language-count", label: "language", action: "region-neurons", targetId: "language" }],
        edges: [{ source: "semantic-count", target: "language-count", kind: "bridge", recordId: "learned-route" }] },
      records: [{ id: "semantic-count", kind: "aggregate", targetId: "semantic" }, { id: "learned-route", kind: "pathway",
        targetId: '["semantic","language"]', detail: "2 saved contacts · 1 negative · 0 zero · 1 positive" }]
    });
    const regional = await (await get("view=region-neurons&subjectId=semantic")).json();
    expect(regional).toMatchObject({ view: "region-neurons", subjectId: "semantic",
      records: [{ id: "n-1", kind: "neuron", label: "Stored alpha" }] });
    expect(JSON.stringify(regional)).not.toContain("private-raw-alias");
    expect(calls.at(-1)).toEqual({ entity: "substrate", pageSize: 32, substrate: { entity: "neurons", zoom: 1, region: "semantic" } });
    expect((await get("view=region-neurons&subjectId=wrong")).status).toBe(409);
    expect((await get("view=region-neurons&subjectId=%0Asemantic")).status).toBe(400);
    expect((await get("view=region-neurons&subjectId=" + "a".repeat(129))).status).toBe(400);
    expect(await (await get("view=region-neurons&subjectId=empty")).json()).toMatchObject({ available: true, records: [] });
    const regionalQueries = calls.length;
    expect(await (await get("view=region-neurons&subjectId=semantic", mini.id)).json()).toMatchObject({ available: false, records: [] });
    expect(calls).toHaveLength(regionalQueries);
    const pathway = (from: string, to: string) => "view=pathway&subjectId=" + encodeURIComponent(JSON.stringify([from, to]));
    expect(await (await get(pathway("semantic", "language"))).json()).toMatchObject({ records: [{ id: "s-1", kind: "synapse" }] });
    expect(calls.at(-1)).toEqual({ entity: "substrate", pageSize: 32,
      substrate: { entity: "synapses", zoom: 1, sourceRegion: "semantic", targetRegion: "language" } });
    expect((await get(pathway("language", "semantic"))).status).toBe(409);
    expect((await get(pathway("semantic", "semantic"))).status).toBe(409);
    expect((await get("view=pathway&subjectId=semantic")).status).toBe(400);
    const bands = await get("view=activation-bands");
    expect(bands.status).toBe(200);
    expect(await bands.json()).toMatchObject({ view: "activation-bands", records: [{ id: "semantic-medium", kind: "aggregate",
      label: "Semantic activity", targetId: '["semantic","medium"]' }], graph: { kind: "activation-bands",
      nodes: expect.arrayContaining([{ id: "semantic-medium", label: "Semantic activity", action: "activation-band", targetId: '["semantic","medium"]' }]) } });
    expect(calls.at(-1)).toEqual({ entity: "substrate", pageSize: 32, substrate: { entity: "overview", zoom: 0.5 } });
    const activationBand = (region: string, band: string) => "view=activation-band&subjectId=" + encodeURIComponent(JSON.stringify([region, band]));
    const band = await (await get(activationBand("semantic", "medium"))).json();
    expect(band).toMatchObject({ view: "activation-band", subjectId: '["semantic","medium"]',
      records: [{ id: "n-1", kind: "neuron", label: "Stored alpha" }] });
    expect(JSON.stringify(band)).not.toContain("private-raw-alias");
    expect(calls.at(-1)).toEqual({ entity: "substrate", pageSize: 32,
      substrate: { entity: "neurons", zoom: 1, region: "semantic", activationBand: "medium" } });
    expect((await get(activationBand("language", "medium"))).status).toBe(409); // Incorrect region.
    expect((await get(activationBand("semantic", "quiet"))).status).toBe(409); // Incorrect band receipt.
    expect((await get(activationBand("semantic", "high"))).status).toBe(409); // Correct receipt, incorrect neuron.
    const bandQueries = calls.length;
    expect((await get(activationBand("semantic", "all"))).status).toBe(400);
    expect(await (await get(activationBand("semantic", "medium"), mini.id)).json()).toMatchObject({ available: false, records: [] });
    expect(calls).toHaveLength(bandQueries);
    const combined = await (await get("view=combined")).json();
    expect(combined).toMatchObject({ view: "combined", available: true,
      records: [{ kind: "pathway", label: "Language route", detail: "2 saved contacts · 1 negative · 0 zero · 1 positive" }],
      graph: { kind: "combined", nodes: expect.arrayContaining([
      expect.objectContaining({ label: "Saved visual region", action: "owners", targetId: "region-a" }),
      expect.objectContaining({ label: "semantic", action: "region-neurons", targetId: "semantic" }),
      expect.objectContaining({ label: "language", action: "region-neurons", targetId: "language" }),
      expect.objectContaining({ label: "stored-module", action: "connections", targetId: "stored-module" }),
      expect.objectContaining({ label: "Saved outline", action: "assembly-members", targetId: "a-1" })
    ]) } });
    expect(JSON.stringify(combined)).not.toMatch(/private-native-path|private-native-owner|private-vault-path|private-raw-alias|private-native-module-page/);
    const selected = combined.records[0];
    expect(selected.targetId).toMatch(/^[a-f0-9-]{36}$/);
    expect(combined.graph.edges).toContainEqual({ kind: "bridge", recordId: selected.id,
      source: combined.graph.nodes.find((node: { label: string }) => node.label === "semantic").id,
      target: combined.graph.nodes.find((node: { label: string }) => node.label === "language").id });
    const combinedPathway = (id: string, cursor?: string) => "view=combined-pathway&subjectId=" + encodeURIComponent(id) +
      (cursor ? "&cursor=" + encodeURIComponent(cursor) : "");
    const contactPage = await (await get(combinedPathway(selected.targetId))).json();
    expect(contactPage).toMatchObject({ view: "combined-pathway", subjectId: selected.targetId,
      records: [{ kind: "synapse", id: "s-1" }] });
    expect(contactPage.graph.nodes.every((node: { action?: string }) => !node.action)).toBe(true);
    expect(contactPage.nextCursor).toMatch(/^[a-f0-9-]{36}$/);
    expect(JSON.stringify(contactPage)).not.toMatch(/private-pathway-worker-cursor|private-source-identity/);
    const nextContact = combinedPathway(selected.targetId, contactPage.nextCursor);
    expect((await get(combinedPathway(selected.targetId, "private-pathway-worker-cursor"))).status).toBe(400);
    expect((await get(combinedPathway(selected.targetId) + "&regionId=root")).status).toBe(400);
    expect((await get(combinedPathway(selected.targetId), mini.id)).status).toBe(409);
    expect(combined.nextCursor).toMatch(/^[a-f0-9-]{36}$/);
    const more = "view=combined&cursor=" + encodeURIComponent(combined.nextCursor);
    const otherCode = await gateway.startPairing({ allowLan: false });
    const other = await (await fetch(base + "/v1/pair", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: otherCode.code, deviceName: "Other fixture" }) })).json();
    expect((await fetch(base + "/v1/brains/" + brain.id + "/map?" + more,
      { headers: { authorization: "Bearer " + other.token } })).status).toBe(409);
    const beforeForeignPathway = calls.length;
    expect((await fetch(base + "/v1/brains/" + brain.id + "/map?" + nextContact,
      { headers: { authorization: "Bearer " + other.token } })).status).toBe(409);
    expect(calls).toHaveLength(beforeForeignPathway);
    changeSnapshot = true;
    expect((await get(combinedPathway(selected.targetId))).status).toBe(409);
    expect((await get(nextContact)).status).toBe(409);
    expect((await get(more)).status).toBe(409);
    changeSnapshot = false;
    expect(await (await get(nextContact)).json()).toMatchObject({ nextCursor: null, records: [{ id: "s-2" }] });
    expect((await get(nextContact)).status).toBe(409);
    const next = await (await get(more)).json();
    expect(next).toMatchObject({ nextCursor: null, graph: { nodes: expect.arrayContaining([
      expect.objectContaining({ label: "stored-module-two" }), expect.objectContaining({ label: "Saved outline" }),
      expect.objectContaining({ label: "Saved visual region" })
    ]) } });
    expect(next.graph.nodes.some((node: { label: string }) => node.label === "stored-module")).toBe(false);
    expect(calls.at(-1)).toMatchObject({ entity: "cortex", cursor: "private-native-module-page-2" });
    expect((await get(more)).status).toBe(409);
    expect((await get(combinedPathway(selected.targetId))).status).toBe(409);
    expect(await (await get(combinedPathway(next.records[0].targetId))).json()).toMatchObject({ records: [{ id: "s-1" }] });
    const queries = calls.length;
    expect(await (await get("view=neurons", mini.id)).json()).toMatchObject({ available: false, records: [] });
    expect(calls).toHaveLength(queries);

    if (process.env.OMNI_BROWSER_TEST_CHROME) {
      const fresh = await gateway.startPairing({ allowLan: false });
      const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME });
      try {
        const page = await browser.newPage();
        page.setDefaultTimeout(4000);
        await page.goto(base + "/companion/");
        await page.getByLabel("One-time code").fill(fresh.code);
        await page.getByRole("button", { name: "Pair", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
        await page.locator("summary").filter({ hasText: "Recovery points and Brain Map" }).click();
        await page.getByRole("button", { name: "Read saved Brain Map", exact: true }).click();
        const topology = page.getByRole("group", { name: "Saved region graph", exact: true });
        const savedRegion = topology.getByRole("button", { name: "Saved visual region", exact: true });
        await savedRegion.waitFor();
        const topologyReads = calls.length;
        expect(await topology.getByRole("button", { name: "2D", exact: true }).getAttribute("aria-pressed", { timeout: 800 })).toBe("true");
        await topology.getByRole("button", { name: "3D", exact: true }).click();
        const origin = await savedRegion.evaluate(node => [node.offsetLeft, node.offsetTop]);
        await topology.getByRole("button", { name: "Rotate graph right", exact: true }).click();
        expect(await savedRegion.evaluate(node => [node.offsetLeft, node.offsetTop])).not.toEqual(origin);
        await topology.getByRole("button", { name: "Reset graph view", exact: true }).click();
        expect(await savedRegion.evaluate(node => [node.offsetLeft, node.offsetTop])).toEqual(origin);
        expect(calls).toHaveLength(topologyReads);
        await topology.getByRole("button", { name: "2D", exact: true }).click();
        expect(await topology.getByRole("button", { name: "2D", exact: true }).getAttribute("aria-pressed")).toBe("true");
        await page.getByRole("button", { name: "Inspect saved assemblies" }).click();
        const open = (text: string) => page.locator("#map-records li").filter({ hasText: text })
          .getByRole("button", { name: "Open", exact: true }).click();
        await open("Saved outline");
        const assemblyGraph = page.getByRole("group", { name: "Saved assembly graph" });
        await assemblyGraph.getByRole("button", { name: "Stored alpha", exact: true }).click();
        await assemblyGraph.getByRole("button", { name: "Open selected neuron", exact: true }).click();
        await page.locator("#map-records").getByText("Stored alpha → Stored beta", { exact: false }).waitFor();
        const synapseGraph = page.getByRole("group", { name: "Saved synapse graph" });
        await synapseGraph.getByRole("button", { name: "Stored beta", exact: true }).click();
        await synapseGraph.getByRole("status").filter({ hasText: "strength 3" }).waitFor();
        await page.getByRole("button", { name: "Inspect saved pathways" }).click();
        const aggregates = page.getByRole("group", { name: "Saved pathway graph" });
        await aggregates.getByRole("button", { name: "semantic", exact: true }).click();
        await aggregates.getByRole("button", { name: "Open pathway: Language route", exact: true }).click();
        await page.getByRole("group", { name: "Saved synapse graph" }).getByRole("button", { name: "Stored beta", exact: true }).waitFor();
        await page.getByRole("button", { name: "Inspect saved activation bands" }).click();
        const activity = page.getByRole("group", { name: "Saved activation bands" });
        await activity.getByRole("button", { name: "Semantic activity", exact: true }).click();
        await activity.getByRole("button", { name: "Open selected activation band", exact: true }).click();
        await page.locator("#map-records").getByText("Stored alpha", { exact: false }).waitFor();
        await page.getByRole("button", { name: "Read combined Brain Map", exact: true }).click();
        const combined = page.getByRole("group", { name: "Combined saved Brain Map" });
        const endpoint = combined.getByRole("button", { name: "semantic", exact: true });
        await endpoint.click();
        const combinedReads = calls.length;
        await combined.getByRole("button", { name: "3D", exact: true }).click();
        await combined.getByRole("button", { name: "Rotate graph up", exact: true }).click();
        expect(await endpoint.getAttribute("aria-pressed")).toBe("true");
        expect(calls).toHaveLength(combinedReads);
        const openCombinedPathway = combined.getByRole("button", { name: "Open pathway: Language route", exact: true });
        changeSnapshot = true;
        await openCombinedPathway.click();
        await page.getByRole("status").filter({ hasText: "Reopen the Brain Map" }).waitFor();
        changeSnapshot = false;
        await openCombinedPathway.click();
        await page.locator("#map-records").getByText("Stored alpha → Stored beta", { exact: false }).waitFor();
        await page.getByRole("button", { name: "Next map page" }).click();
        await page.getByRole("button", { name: "Next map page" }).waitFor({ state: "hidden" });
        await page.getByRole("button", { name: "Read combined Brain Map", exact: true }).click();
        await combined.getByRole("button", { name: "semantic", exact: true }).click();
        await combined.getByRole("button", { name: "Open saved region neurons", exact: true }).click();
        await page.locator("#map-records").getByText("Stored alpha", { exact: false }).waitFor();
        expect(await page.locator("#map-records").getByText("Stored beta", { exact: false }).count()).toBe(0);
        await page.getByRole("button", { name: "Read combined Brain Map", exact: true }).click();
        await combined.getByRole("button", { name: "Saved outline", exact: true }).click();
        await combined.getByRole("button", { name: "Open selected assembly", exact: true }).click();
        await page.getByRole("group", { name: "Saved assembly graph" }).getByRole("button", { name: "Stored alpha", exact: true }).waitFor();
        await page.getByRole("button", { name: "Read combined Brain Map", exact: true }).click();
        changeSnapshot = true;
        await page.getByRole("button", { name: "Next map page" }).click();
        await page.getByRole("status").filter({ hasText: "Reopen the Brain Map" }).waitFor();
        await combined.getByRole("button", { name: "stored-module", exact: true }).waitFor();
        changeSnapshot = false;
        await page.getByRole("button", { name: "Next map page" }).click();
        await combined.getByRole("button", { name: "stored-module-two", exact: true }).waitFor();
        await page.getByRole("button", { name: "Read combined Brain Map", exact: true }).click();
        await combined.getByRole("button", { name: "stored-module", exact: true }).click();
        await combined.getByRole("button", { name: "Open stored connections", exact: true }).click();
        await page.getByRole("group", { name: "Saved connection graph" }).getByRole("button", { name: "Column 1", exact: true }).waitFor();
      } finally { await browser.close(); }
    }
    let beginRead!: () => void;
    let finishRead!: () => void;
    const started = new Promise<void>(resolve => { beginRead = resolve; });
    const allowRead = new Promise<void>(resolve => { finishRead = resolve; });
    pausePathway = () => { beginRead(); return allowRead; };
    const selectedURL = combinedPathway(next.records[0].targetId);
    const pending = get(selectedURL);
    await started;
    try { await gateway.revoke(paired.device.id); }
    finally { finishRead(); }
    expect((await pending).status).toBe(409);
    expect((await get(selectedURL)).status).toBe(401);
  } finally { await gateway.stop(); await rm(root, { recursive: true, force: true }); }
}, 15_000);
