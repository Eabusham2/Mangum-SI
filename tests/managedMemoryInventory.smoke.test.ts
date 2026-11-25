/** Explicit opt-in: one numeric census of this runner's own process family.
 * No brain, UI, external provider, target-memory read/write, or neural import.
 */
import { resolve } from "node:path";
import { expect, it } from "vitest";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory, validManagedProcessBirth } from "../src/main/managedMemoryInventory";

it.skipIf(process.env.OMNI_OWNED_PROCESS_INVENTORY_SMOKE !== "1")("observes one bounded native numeric frame for the owned runner family", async () => {
  const launch = managedMemoryInventoryLaunch({ appPath: resolve(".") });
  const sample = await readManagedMemoryInventory(launch, [process.pid]);
  const root = sample.inventory.rows.find(row => row.pid === process.pid);
  expect(root).toBeDefined(); expect(validManagedProcessBirth(root?.birthToken)).toBe(true);
  expect(sample.inventory.rows.every(row => Number.isSafeInteger(row.rssBytes) && row.rssBytes >= 0)).toBe(true);
  expect(sample.inventory.rows.length).toBe(sample.sampledProcessCount);
  console.log(JSON.stringify({ ownedFamilyRows: sample.sampledProcessCount, rootBirthValid: true, byteCountShapeValid: true }));
}, 5000);
