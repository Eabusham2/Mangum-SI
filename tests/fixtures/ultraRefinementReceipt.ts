/** Closed file/protocol fixture, not empirical or numerical refinement proof. */
export function refinementReceipt(regionId: string) {
  return { format: "omni-ultra-native-connectivity-refinement", version: 1, regionId, reason: "redundancy",
    currentProjectionAlgebraicallyEquivalent: true, bitwiseRoundoffEquivalentForAllInputsProven: false,
    empiricallyProbed: [], algebraicallyProtected: [], removedContacts: [["I", "II", 0]], removedLogicalContacts: 1,
    physicalDiskSpaceReclaimed: false, allPossibleKnowledgeProven: false, futureLearningEquivalent: false,
    ageOrUseFrequencyEvidence: false, allSixRolesChecked: false, recoveryStateRetained: true };
}
