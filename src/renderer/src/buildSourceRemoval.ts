/** Retire native source custody before hiding it from the pending Build. */
export async function detachBuildSource(
  resource: { id: string; kind: string },
  discard: ((id: string) => Promise<boolean>) | undefined,
  onDetached: (id: string) => void
): Promise<void> {
  if (resource.kind !== "web" && discard) await discard(resource.id);
  // False means already absent. A refusal/error throws and leaves the source visible.
  onDetached(resource.id);
}
