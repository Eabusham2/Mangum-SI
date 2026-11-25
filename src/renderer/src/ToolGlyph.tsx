import type { ToolIcon } from "../../shared/toolIcons";
import { normalizeToolIcon } from "../../shared/toolIcons";
import { Icon, type IconName } from "./icons";
import { useMemo } from "react";

/** No tool-owned elements, attributes, styles or network URLs are rendered. */
export function ToolGlyph({ declaredIcon, fallback, size = 15 }: {
  declaredIcon?: ToolIcon; fallback: IconName; size?: number;
}) {
  const icon = useMemo(() => {
    try { return declaredIcon ? normalizeToolIcon(declaredIcon) : undefined; }
    catch { return undefined; /* Old or malformed metadata uses the ordinary category. */ }
  }, [declaredIcon]);
  if (!icon) return <Icon name={fallback} size={size} />;
  if (icon.kind === "builtin") return <Icon name={icon.name} size={size} />;
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" overflow="hidden" fill="none"
    stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">
    {icon.paths.map((path, index) => <path key={index} d={path} />)}
  </svg>;
}
