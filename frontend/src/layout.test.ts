import { describe, expect, it } from "vitest";
// @ts-ignore node built-ins are available in the Vitest runtime
import { readFileSync } from "node:fs";
// @ts-ignore node built-ins are available in the Vitest runtime
import { resolve } from "node:path";

describe("layout CSS regression guards", () => {
  const dir = (import.meta as unknown as { dirname: string }).dirname;
  const css = readFileSync(resolve(dir, "index.css"), "utf8") as string;

  it("prevents mobile horizontal overflow by constraining grid children", () => {
    // Regression: on narrow viewports the .panel grid item expanded to its
    // min-content width (filters/export rows), causing horizontal page overflow.
    expect(css).toContain("grid-template-columns: minmax(0, 1fr)");
    expect(css).toMatch(/\.panel\s*\{[^}]*min-width:\s*0/);
  });
});
