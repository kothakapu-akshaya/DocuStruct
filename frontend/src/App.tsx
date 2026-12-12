import { useEffect, useState } from "react";

import { fetchHealth, type HealthStatus } from "./lib/api";

type ConnectionState =
  | { kind: "loading" }
  | { kind: "online"; health: HealthStatus }
  | { kind: "offline"; message: string };

function App() {
  const [connection, setConnection] = useState<ConnectionState>({
    kind: "loading",
  });

  useEffect(() => {
    const controller = new AbortController();

    fetchHealth(controller.signal)
      .then((health) => setConnection({ kind: "online", health }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        const message =
          error instanceof Error ? error.message : "Unknown connection error";
        setConnection({ kind: "offline", message });
      });

    return () => controller.abort();
  }, []);

  return (
    <main className="shell">
      <header className="masthead">
        <p className="eyebrow">Offline document intelligence</p>
        <h1>DocuStruct</h1>
        <p className="lede">
          Turn printed documents into structured, editable and searchable
          records — entirely on this machine.
        </p>
      </header>

      <section className="panel" aria-labelledby="status-heading">
        <h2 id="status-heading">System status</h2>
        {connection.kind === "loading" && (
          <p className="status status--pending" role="status">
            Checking backend connection…
          </p>
        )}
        {connection.kind === "online" && (
          <p className="status status--online" role="status">
            Backend online — {connection.health.service} v
            {connection.health.version}
          </p>
        )}
        {connection.kind === "offline" && (
          <p className="status status--offline" role="alert">
            Backend unreachable — {connection.message}
          </p>
        )}
        <p className="hint">
          Document upload, OCR and extraction arrive in later phases. This
          build verifies the frontend, API and tooling foundation.
        </p>
      </section>
    </main>
  );
}

export default App;
