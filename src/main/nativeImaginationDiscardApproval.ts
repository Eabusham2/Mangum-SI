import type { BrowserWindow } from "electron";
import type { NativeImaginationDiscardTarget } from "../shared/nativeImaginationDiscard";

const key = {}, approved = new WeakMap<NativeImaginationDiscardApproval, NativeImaginationDiscardTarget>();

export function requireNativeImaginationDiscardApproval(value: unknown, target: NativeImaginationDiscardTarget):
  asserts value is NativeImaginationDiscardApproval {
  if (!(value instanceof NativeImaginationDiscardApproval) || approved.get(value) !== target)
    throw new Error("Native discard needs the actual operator decision for this exact prepared target.");
}

/** Actual local operator decision, never a renderer boolean or journal DTO. */
export class NativeImaginationDiscardApproval {
  private constructor(issuer: object, private readonly target: NativeImaginationDiscardTarget) {
    if (issuer !== key) throw new Error("Native media discard has no caller-issued approval.");
    approved.set(this, target); Object.freeze(this);
  }
  static async confirm(window: BrowserWindow | undefined, target: NativeImaginationDiscardTarget,
    brainName: string): Promise<NativeImaginationDiscardApproval | undefined> {
    if (window?.isDestroyed()) throw new Error("The requesting window closed before discard confirmation.");
    const { dialog } = await import("electron");
    const options = { type: "warning" as const, title: "Discard temporary media data",
      message: `Discard temporary media data for ${brainName}?`,
      detail: `${target.temporaryFiles.toLocaleString()} temporary files (${target.temporaryBytes.toLocaleString()} bytes). ` +
        "Saved brain state, source/cue/intent, results and partial or completed artifacts are kept. " +
        "An unsettled neural operation may remain paused. This does not undo or finish it.",
      buttons: ["Keep data", "Discard temporary data"], defaultId: 0, cancelId: 0, noLink: true };
    const choice = window ? await dialog.showMessageBox(window, options) : await dialog.showMessageBox(options);
    return choice.response === 1 ? new NativeImaginationDiscardApproval(key, target) : undefined;
  }
  require(target: NativeImaginationDiscardTarget): void {
    requireNativeImaginationDiscardApproval(this, target);
  }
}
