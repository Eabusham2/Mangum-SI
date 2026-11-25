/** Numeric-only canonical OS creation identities, shared by parser and registry. */
export function validManagedProcessBirth(value: unknown): value is string {
  if (typeof value !== "string") return false;
  return /^linux:[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}:[1-9][0-9]{0,19}$/.test(value) ||
    /^darwin:[1-9][0-9]{0,19}:(?:0|[1-9][0-9]{0,5})$/.test(value) ||
    /^win32:[1-9][0-9]{0,19}$/.test(value);
}
