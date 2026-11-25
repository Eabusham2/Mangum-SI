export const FIRST_BRAIN_GUIDE_KEY = "omni:first-brain-guide:v1";
export type GuidePlayback = "paused" | "play" | "fast";
export const guideDelay = (playback: GuidePlayback): number | undefined =>
  playback === "paused" ? undefined : playback === "fast" ? 1_800 : 7_200;

export const firstBrainGuideCards = [
  { step: 0, title: "Give your brain an identity", body: "Choose a name you can recognize in Home. This creates a fresh local brain—not a downloaded pre-trained model. You can change its settings later.", target: "Name" },
  { step: 1, title: "Choose its first learning materials", body: "Add your files or select starter materials. Start with Small on a modest device; you can combine types or add more later. Remove a source before Create to exclude it. Downloading is not training.", target: "Initial learning" },
  { step: 2, title: "RCC means your resource and context choices", body: "Start with Auto for a balanced device-sized plan. Select your learning sources first, then review the fit. A larger context or dataset is not automatically better—and both need time and memory.", target: "Memory & storage" },
  { step: 2, title: "Context is current working space", body: "Context holds what the brain is working with now; it is not its total learned knowledge. Auto leaves room for useful work. Extended can use storage; Manual lets you choose a window that still has to pass the live fit check.", target: "Working memory" },
  { step: 2, title: "RAM keeps active work fast", body: "The Omni-wide RAM allocation covers the model, training, context, media and agents together. Auto leaves headroom. An Advanced cap sets a cooperative budget—not extra installed RAM or a guaranteed OS-enforced hard limit.", target: "Omni-wide RAM" },
  { step: 2, title: "GPU memory and drive spill", body: "Under GPU memory & drives, review available devices and their allocations. VRAM is a GPU’s memory; unified memory is shared, not counted twice. Drive spill holds colder state when allowed, but is slower. Keep checkpoint and OS reserve space free.", target: "GPU memory & drives" },
  { step: 3, title: "Grant only the access you want", body: "Choose system access deliberately. Off blocks access; approval-based access asks for risky actions. Full Authority is broader. You can review individual tools, connected apps and add-ons later in Tools.", target: "System access" },
  { step: 3, title: "Review, then create when you are ready", body: "Check the source list and memory fit. Only your Create click starts the real build and initial learning. Chat opens after initial learning finishes; you can keep teaching it through Learn and Training & evolution. The tutorial never builds for you.", target: "Review and Create" }
] as const;

export function shouldOfferFirstBrainGuide(storage?: Pick<Storage, "getItem">): boolean {
  try { return storage?.getItem(FIRST_BRAIN_GUIDE_KEY) !== "done"; } catch { return true; }
}
export function finishFirstBrainGuide(storage?: Pick<Storage, "setItem">): void {
  try { storage?.setItem(FIRST_BRAIN_GUIDE_KEY, "done"); } catch { /* The current guide still closes. */ }
}

export function firstGuideCardForStep(step: number): number {
  return Math.max(0, firstBrainGuideCards.findIndex(card => card.step === step));
}
