/** Renderer-only focus ownership. A retired/hidden pane cannot clear a newer
 * owner's native controls; revisions stay monotonic across different brains. */
export class FocusedWorkspaceOwner {
  private owner?: symbol;
  private revision = 0;
  claim(owner: symbol): void { this.owner = owner; }
  owns(owner: symbol): boolean { return this.owner === owner; }
  release(owner: symbol): boolean { if (!this.owns(owner)) return false; this.owner = undefined; return true; }
  nextRevision(owner: symbol): number | undefined { return this.owns(owner) ? ++this.revision : undefined; }
}
