/** A response may update only the current mounted API and newest request. */
export class RendererRequestOwner<T> {
  private generation = 0;
  private mounted = false;
  private api?: T;
  activate(api: T): () => boolean { this.api = api; this.mounted = true; return this.next(api); }
  next(api: T): () => boolean { const generation = ++this.generation; return () => this.mounted && this.api === api && this.generation === generation; }
  retire(api: T): void { if (this.api === api) { this.mounted = false; this.generation++; } }
}
