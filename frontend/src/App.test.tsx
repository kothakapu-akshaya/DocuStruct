import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import App from "./App";

describe("App", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("shows the backend status when the health check succeeds", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          status: "ok",
          service: "DocuStruct API",
          version: "0.1.0",
        }),
      }),
    );

    render(<App />);

    expect(
      screen.getByText(/checking backend connection/i),
    ).toBeInTheDocument();
    expect(
      await screen.findByText(/backend online/i),
    ).toBeInTheDocument();
  });

  it("shows an error when the backend is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new Error("Failed to fetch")),
    );

    render(<App />);

    expect(
      await screen.findByRole("alert"),
    ).toHaveTextContent(/backend unreachable/i);
  });

  it("reports a non-success HTTP response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({ ok: false, status: 503 }),
    );

    render(<App />);

    expect(await screen.findByRole("alert")).toHaveTextContent(/status 503/i);
  });
});
