/** Vite embeds these immutable shipped curriculum sources for provenance
 * hashing only; importing this text never executes Python. */
declare module "*.py?raw" {
  const source: string;
  export default source;
}
