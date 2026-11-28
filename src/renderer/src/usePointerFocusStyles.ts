import { useEffect } from "react";

const navigationKeys = new Set(["Enter", " ", "Escape", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown"]);

/** Text fields and already-focused controls can match :focus-visible after a click. */
export function usePointerFocusStyles() {
  useEffect(() => {
    const root = document.documentElement;
    const pointer = () => root.setAttribute("data-pointer-focus", "");
    const keyboard = (event: KeyboardEvent) => {
      const editing = event.target instanceof Element && event.target.closest("input, textarea, [contenteditable]:not([contenteditable='false'])");
      if (event.key === "Tab" || (!editing && navigationKeys.has(event.key))) root.removeAttribute("data-pointer-focus");
    };
    document.addEventListener("pointerdown", pointer, true);
    document.addEventListener("keydown", keyboard, true);
    return () => {
      document.removeEventListener("pointerdown", pointer, true);
      document.removeEventListener("keydown", keyboard, true);
      root.removeAttribute("data-pointer-focus");
    };
  }, []);
}
