/** Product identity only. Portable .omni formats and engine identities stay unchanged. */
export const PRODUCT_NAME = "Mangum SI";
export const PRODUCT_SHORT_NAME = "Mangum";
export const PRODUCT_DATA_DIRECTORY = "MangumSI";
export const MANGUM_EDITION = true;
export const PRODUCT_APP_ID = "si.mangum.studio";
export const PRODUCT_DATA_ENVIRONMENT_VARIABLE = "MANGUM_SI_DATA_DIR";
/** Read-only compatibility with installed data from before the product rename. */
export const LEGACY_PRODUCT_DATA_IDENTITY = {
  directory: "MagnumAI",
  environmentVariable: "MAGNUM_AI_DATA_DIR"
} as const;
/** Public sister-repository release identity; never the upstream Omni feed. */
export const PRODUCT_RELEASE_REPOSITORY = "Eabusham2/Mangum-SI";
export const PRODUCT_PUBLISHED_ASSET_PREFIX = "Mangum.SI";
