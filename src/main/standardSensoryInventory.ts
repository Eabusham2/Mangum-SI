/** New Standard's same-brain sensory feedback leaves, not another media model.
 * Mirrors standard_sensory_layout.py and the existing native16 row packing.
 */
function integer(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 1) throw new Error(`Standard sensory ${name} must be a positive safe integer.`);
  return value;
}

export function standardSensoryLayout(width: number, channels: number) {
  integer(width, "width"); integer(channels, "channel count");
  const result: { name: string; inputFeatures: number; outputFeatures: number; biasColumns: number }[] = [];
  const linear = (name: string, inputFeatures: number, outputFeatures: number) => {
    integer(inputFeatures, "input width"); integer(outputFeatures, "output width");
    result.push({ name, inputFeatures, outputFeatures, biasColumns: outputFeatures });
  };
  for (const modality of ["vision", "image", "audio", "video"]) {
    const input = channels * (modality === "vision" ? 2 : 1) + 4;
    linear(`${modality}_spatial`, input, width);
    linear(`${modality}_salience`, input, 1);
  }
  linear("concept_feedback", width * 2, width);
  linear("sensory_prediction", width, width);
  return result;
}

export function standardSensoryInventory(width: number, channels: number) {
  const result = { owners: 0, logicalContacts: 0, packedSignBytes: 0, connectionStateBytes: 0,
    packedLearnedStateBytes: 0, rowResistanceBytes: 0, gainAndRateBytes: 0,
    parallelTopologyControlBytes: 0, autogradTriggerBytes: 0, metadataReserveBytes: 0,
    maximumProjectionBytes: 0, maximumUpdateScratchBytes: 0 };
  for (const spec of standardSensoryLayout(width, channels)) {
    const rows = spec.outputFeatures, input = spec.inputFeatures, bias = spec.biasColumns;
    const contacts = rows * input + bias, signs = rows * Math.ceil(input / 4) + Math.ceil(bias / 4);
    result.owners++;
    result.logicalContacts += contacts; result.packedSignBytes += signs;
    result.connectionStateBytes += contacts; result.packedLearnedStateBytes += signs + contacts;
    result.rowResistanceBytes += rows + 1; result.gainAndRateBytes += 8;
    result.parallelTopologyControlBytes += 8; result.autogradTriggerBytes += 4;
    result.metadataReserveBytes += 16384;
    result.maximumProjectionBytes = Math.max(result.maximumProjectionBytes, signs + contacts + rows + 1 + 20);
    result.maximumUpdateScratchBytes = Math.max(result.maximumUpdateScratchBytes,
      Math.min(64, rows) * (Math.ceil(input / 4) * 4) * 256, Math.ceil(bias / 4) * 4 * 256);
  }
  if (Object.values(result).some(value => !Number.isSafeInteger(value) || value < 0)) {
    throw new Error("Standard sensory inventory exceeds exact safe integer accounting.");
  }
  return result;
}
