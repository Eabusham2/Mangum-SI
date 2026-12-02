interface ProbeTrack {
  enabled: boolean;
  readyState: string;
  getSettings(): { echoCancellation?: boolean | string };
  stop(): void;
}
interface ProbeStream { getTracks(): ProbeTrack[]; getAudioTracks(): ProbeTrack[] }
interface ProbeNode { connect(node: unknown): unknown; disconnect(): unknown }
interface ProbeAudioContext {
  state: string;
  destination: unknown;
  resume?(): Promise<void>;
  close(): Promise<void>;
  createMediaStreamSource(stream: ProbeStream): ProbeNode;
  createGain(): ProbeNode & { gain: { value: number } };
  createAnalyser(): ProbeNode & { fftSize: number; getFloatTimeDomainData(samples: Float32Array): void };
}
interface AcousticEnvironment {
  AudioContext?: new () => ProbeAudioContext;
  getUserMedia?: (constraints: MediaStreamConstraints) => Promise<ProbeStream>;
  now(): number;
  startTimer(run: () => void): () => void;
}

export function browserAcousticEnvironment(): AcousticEnvironment;
export function createAcousticBargeIn(environment: AcousticEnvironment, onInterrupt: () => void,
  onUnavailable?: () => void): { prepare(): Promise<boolean>; arm(keepTrackForRecognition?: boolean, waitForQuiet?: boolean): boolean;
    disarm(): void; close(): void; liveAudioTrack(): ProbeTrack | undefined };
