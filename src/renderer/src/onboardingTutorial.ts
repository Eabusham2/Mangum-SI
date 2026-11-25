/** Presentation-only tutorial data. Nothing here creates, loads or teaches a brain. */
export type OnboardingOutcome = "completed" | "skipped";
export type OnboardingStepId = "home" | "profile" | "setup" | "resources" | "workspace" | "features" | "simulation" | "chat" | "credits";
export type TutorialSpeed = "normal" | "fast";

export const ONBOARDING_STORAGE_KEY = "omni:onboarding:v1";
export const ONBOARDING_GITHUB_URL = "https://github.com/Eabusham2/Omni-AGI";
export const ONBOARDING_EMAIL_URL = "mailto:eabusham2@gmail.com";
export const TUTORIAL_FAST_MULTIPLIER = 4;

export const ONBOARDING_STEPS: ReadonlyArray<{
  id: OnboardingStepId; label: string; title: string; description: string; durationMs: number;
}> = [
  { id: "home", label: "Home", title: "Your first look at Omni", durationMs: 9000,
    description: "Meet the app before you build. The demos are simulated: no brain, download or training starts here. About you is optional and saves only when you choose Save." },
  { id: "profile", label: "About you", title: "What would you like Omni to know?", durationMs: 14000,
    description: "Every field is optional. Add personal details, pasted memories or Obsidian vault notes. Skip now, or explicitly save a private profile on this device and edit it later through Guide." },
  { id: "setup", label: "Setup", title: "Give your brain a starting point", durationMs: 14000,
    description: "Name it, choose initial learning material, size its resources, then review access. Initial learning finishes before chat opens." },
  { id: "resources", label: "Resources", title: "Memory & storage, without the guesswork", durationMs: 18000,
    description: "RCC management means balancing resources and working context. Start with Auto, then change only what your device needs." },
  { id: "workspace", label: "Chat", title: "One conversation, room to explore", durationMs: 13000,
    description: "Chat is the center. Attach a file for the current task, choose Learn to teach from it, and steer a reply without starting it over." },
  { id: "features", label: "Features", title: "Grow your workspace when you need it", durationMs: 15000,
    description: "Explore learning, the brain map, connected tools and add-ons. These options extend the app around the same native brain." },
  { id: "simulation", label: "Brain demo", title: "One brain, connected regions", durationMs: 10000,
    description: "A simplified animation: input enters working context, connected regions exchange activity, and experience can gradually change learned state." },
  { id: "chat", label: "Live demo", title: "A quick scripted conversation", durationMs: 13000,
    description: "Watch a pretend reply, a steer and a queued message. This is a UI demo, not a model response or a promise of training results." },
  { id: "credits", label: "Ready", title: "Make it your own", durationMs: 0,
    description: "The real setup has a short reminder guide too. You can replay this tour from Home whenever you want." }
];

type TutorialStorage = Pick<Storage, "getItem" | "setItem">;
export function shouldOfferOnboarding(storage?: TutorialStorage): boolean {
  try {
    const value: unknown = JSON.parse(storage?.getItem(ONBOARDING_STORAGE_KEY) ?? "null");
    if (!value || typeof value !== "object") return true;
    const state = value as { version?: unknown; outcome?: unknown };
    return state.version !== 1 || (state.outcome !== "completed" && state.outcome !== "skipped");
  } catch { return true; }
}

/** Returns false when persistence is unavailable; the caller can still dismiss this session. */
export function recordOnboardingOutcome(storage: TutorialStorage | undefined, outcome: OnboardingOutcome): boolean {
  try {
    if (!storage) return false;
    storage.setItem(ONBOARDING_STORAGE_KEY, JSON.stringify({ version: 1, outcome }));
    return true;
  } catch { return false; }
}

export function tutorialElapsedDelta(realElapsedMs: number, speed: TutorialSpeed): number {
  if (!Number.isFinite(realElapsedMs) || realElapsedMs < 0) return 0;
  // A suspended tab must not skip the entire tour after it wakes up.
  return Math.min(realElapsedMs, 250) * (speed === "fast" ? TUTORIAL_FAST_MULTIPLIER : 1);
}

export function nextTutorialStep(index: number): number {
  if (!Number.isFinite(index)) return 0;
  return Math.min(Math.max(0, Math.trunc(index) + 1), ONBOARDING_STEPS.length - 1);
}

export const DEMO_CHAT_REPLY = "Let’s make a small plan: gather your notes, choose one clear question, then work through it together.";
export const DEMO_CHAT_STEERED_REPLY = "Short version: one question, your notes, one step at a time.";
export const DEMO_CHAT_FOLLOWUP = "Next, attach the notes for this task. Use Learn only when you want them included in ongoing learning.";

export function demoChatFrame(elapsedMs: number, reducedMotion = false): {
  pondering: boolean; reply: string; steer: boolean; queued: boolean; followup: boolean; complete: boolean;
} {
  const elapsed = reducedMotion ? 12000 : Math.max(0, elapsedMs);
  const steered = elapsed >= 4400;
  const firstReply = DEMO_CHAT_REPLY.slice(0, Math.max(0, Math.floor((elapsed - 1400) / 19)));
  const steeredReply = DEMO_CHAT_STEERED_REPLY.slice(0, Math.max(0, Math.floor((elapsed - 4700) / 19)));
  // A steer changes the continuing task; it must never erase the reply already shown.
  const reply = steered && steeredReply ? `${firstReply}\n\n${steeredReply}` : firstReply;
  return { pondering: elapsed < 1400, reply, steer: elapsed >= 4200 && elapsed < 7000,
    queued: elapsed >= 6500 && elapsed < 9000, followup: elapsed >= 9000, complete: elapsed >= 11200 };
}

export const ONBOARDING_FEATURES = [
  { id: "learning", icon: "database", title: "Training & Evolution",
    detail: "Add files, websites or media for directed learning. Review progress and keep the same brain growing; adding more material is not an instant intelligence guarantee." },
  { id: "map", icon: "brain", title: "Brain map",
    detail: "Explore the brain’s connected parameters and activity in 2D or 3D. The tour drawing is illustrative; the real map reads that brain’s available state." },
  { id: "tools", icon: "terminal", title: "Tools & permissions",
    detail: "Choose Off, Ask, Auto or Full for supported actions. Keep Ask for unfamiliar tools. Connecting an account does not grant every action permission." },
  { id: "apps", icon: "plus", title: "Connected apps & MCP",
    detail: "Connect services or local tools, supply their required account or API details, and select which brains can use them. Some integrations need backend setup first." },
  { id: "addons", icon: "code", title: "Add-ons & custom tools",
    detail: "Install or author modules that add panels, tools, themes and learning formats. Review source and requested access; only enable code you trust." },
  { id: "media", icon: "image", title: "Imagination & voice",
    detail: "Ask for images, audio or video in chat, or start a voice call. Native imagination uses regions of the same brain; useful results depend on what it has learned." }
] as const;
