import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

describe("layout CSS regression guards", () => {
  const css = readFileSync(resolve(import.meta.dirname, "index.css"), "utf8");

  it("prevents mobile horizontal overflow by constraining grid children", () => {
    // Regression: on narrow viewports the .panel grid item expanded to its
    // min-content width (filters/export rows), causing horizontal page overflow.
    expect(css).toContain("grid-template-columns: minmax(0, 1fr)");
    expect(css).toMatch(/\.panel\s*\{[^}]*min-width:\s*0/);
  });
});
