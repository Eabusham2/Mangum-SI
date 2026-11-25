/** Ultra-only encoded projection inventory; never changes legacy tier sizing. */
import { nativeCoreInventory, type NativeArchitectureShape } from "./nativeCoreInventory";

export function ultraProjectionInventory(shape: NativeArchitectureShape) {
  const counts = { logicalParameters: 0, packedSignBytes: 0,
    packedStrengthBytes: 0, packedResistanceBytes: 0, projectionOwners: 0 };
  const baseline = nativeCoreInventory(shape, "block-sparse-v1", 2, (layout) => {
    const { inputFeatures: width, outputFeatures: rows, biasColumns: bias, repeat } = layout;
    if (![width, rows, bias, repeat].every((value) => Number.isSafeInteger(value) && value >= 0)) {
      throw new Error("Ultra projection geometry needs nonnegative safe integers.");
    }
    counts.projectionOwners += repeat;
    counts.logicalParameters += repeat * (rows * width + bias);
    counts.packedSignBytes += repeat * (rows * Math.ceil(width * 2 / 8) + Math.ceil(bias * 2 / 8));
    counts.packedStrengthBytes += repeat * (rows * Math.ceil(width * 5 / 8) + Math.ceil(bias * 5 / 8));
    counts.packedResistanceBytes += repeat * (rows * Math.ceil(width * 4 / 8) + Math.ceil(bias * 4 / 8));
  });
  if (counts.logicalParameters !== baseline.logicalParameters || counts.packedSignBytes !== baseline.packedWeightBytes) {
    throw new Error("Ultra projection inventory lost native constructor coverage.");
  }
  const packedLearnedBytes = counts.packedSignBytes + counts.packedStrengthBytes + counts.packedResistanceBytes;
  if (![...Object.values(counts), packedLearnedBytes].every(Number.isSafeInteger)) {
    throw new Error("Ultra projection geometry exceeds exact integer accounting.");
  }
  return { ...counts, packedLearnedBytes };
}

// Same explicit families as the native pure layout. Cross-language fixtures
// bind the counts; these names are not user-editable dynamics controls.
const cellControls = ["integration_tau", "threshold", "adaptation_gain", "trace_tau",
  "response_rise_tau", "response_decay_span", "modulation_gain", "competition_gain",
  "branch0_tau", "branch1_tau", "branch0_route", "branch1_route", "branch0_mix", "branch1_mix"];
const coordinationControls = ["gate_bias", "gate_input", "gate_feedback", "gate_state", "gate_pending", "transmission_delay"];
const cellActivity = ["membrane", "response_rise", "response_decay", "recent_input", "recent_activity",
  "activity", "modulation", "competition", "branch0", "branch1"];

/** Exact scaffold part only; variable queued activity needs live admission. */
export function ultraCorticalInventory(shape: Pick<NativeArchitectureShape, "dModel">) {
  const width = shape.dModel;
  if (!Number.isSafeInteger(width) || width < 1) throw new Error("Cortical width must be a positive safe integer.");
  const roles = 6;
  const controls = cellControls.length + coordinationControls.length;
  const owners = roles * roles;
  const counts = { roleCount: roles, projectionOwners: owners,
    logicalParameters: owners * width * width,
    packedSignBytes: owners * width * Math.ceil(width * 2 / 8),
    packedStrengthBytes: owners * width * Math.ceil(width * 5 / 8),
    packedResistanceBytes: owners * width * Math.ceil(width * 4 / 8),
    learnedCellControlCount: roles * controls * width,
    learnedCellControlBytes: roles * controls * width,
    creditRemainderBytes: roles * controls * width * 2,
    controlHeaderBytes: 5 * 8 + 4,
    minimumFloat32CursorPayloadBytes: width * (roles * (cellActivity.length * 4 + 16) + 4) + 8 + 4096,
    retainedReadoutBytesPerToken: width * 4 };
  const packedLearnedBytes = counts.packedSignBytes + counts.packedStrengthBytes + counts.packedResistanceBytes;
  const compactControlPayloadBytes = counts.learnedCellControlBytes + counts.creditRemainderBytes + counts.controlHeaderBytes;
  if (![...Object.values(counts), packedLearnedBytes, compactControlPayloadBytes].every(Number.isSafeInteger)) {
    throw new Error("Ultra cortical geometry exceeds exact integer accounting.");
  }
  return { ...counts, packedLearnedBytes, compactControlPayloadBytes };
}

export interface UltraRegionalHeadLayout {
  name: string;
  constructor: "PackedAdaptiveBitLinear";
  inputFeatures: number;
  outputFeatures: number;
  biasColumns: number;
  repeat: 1;
  initialLevel: 0 | null;
}

/** Same pure geometry consumed by Ultra's actual native regional constructor. */
export function ultraRegionalHeadLayout(ideaDim: number, modalityChannels: number, actionKinds: number): readonly UltraRegionalHeadLayout[] {
  if (![ideaDim, modalityChannels, actionKinds].every((value) => Number.isSafeInteger(value) && value >= 1 && value <= 2 ** 31 - 1)) {
    throw new Error("Ultra regional dimensions must be positive exact bounded integers.");
  }
  const result: UltraRegionalHeadLayout[] = [];
  const linear = (name: string, inputFeatures: number, outputFeatures: number, zero = false) => {
    result.push(Object.freeze({ name, constructor: "PackedAdaptiveBitLinear" as const, inputFeatures,
      outputFeatures, biasColumns: outputFeatures, repeat: 1, initialLevel: zero ? 0 : null }));
  };
  for (const name of ["vision", "image", "audio", "video"]) {
    const channels = modalityChannels * (name === "vision" ? 2 : 1);
    linear(`${name}_spatial`, channels + 4, ideaDim);
    linear(`${name}_salience`, channels + 4, 1);
  }
  linear("spatial_input", 5, ideaDim);
  linear("concept_feedback", 2 * ideaDim, ideaDim, true);
  linear("sensory_prediction", ideaDim, ideaDim);
  linear("transition", 3 * ideaDim + 2, ideaDim, true);
  linear("spatial_transition", 3 * ideaDim + 2, 4, true);
  linear("action_gate", ideaDim, actionKinds, true);
  return Object.freeze(result);
}
