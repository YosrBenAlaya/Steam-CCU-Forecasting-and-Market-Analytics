import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { withFrontendModules } from "./vite-loader.mjs";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function sampleRequest() {
  return {
    game_name: "Example Game",
    observations: [
      { month: "2025-11", avg_players: 100 },
      { month: "2025-12", avg_players: 120 },
      { month: "2026-01", avg_players: 115 },
      { month: "2026-02", avg_players: 130 },
      { month: "2026-03", avg_players: 140 },
      { month: "2026-04", avg_players: 150 },
    ],
  };
}

await withFrontendModules(["/src/lib/api.ts"], async (apiModule) => {
  const { ApiError, checkApiHealth, predictNextMonth } = apiModule;

  describe("FastAPI client helpers", () => {
    it("returns a clear network ApiError when backend is unavailable", async () => {
      globalThis.fetch = async () => {
        throw new TypeError("Failed to fetch");
      };

      await assert.rejects(
        () => predictNextMonth(sampleRequest()),
        (error) => {
          assert.ok(error instanceof ApiError);
          assert.equal(error.kind, "network");
          assert.equal(error.status, null);
          assert.match(error.message, /Unable to connect to the prediction service/i);
          return true;
        },
      );
    });

    it("surfaces HTTP 422 FastAPI validation detail clearly", async () => {
      globalThis.fetch = async () =>
        new Response(
          JSON.stringify({
            detail: "At least six consecutive monthly observations are required.",
          }),
          {
            status: 422,
            headers: { "Content-Type": "application/json" },
          },
        );

      await assert.rejects(
        () => predictNextMonth(sampleRequest()),
        (error) => {
          assert.ok(error instanceof ApiError);
          assert.equal(error.kind, "validation");
          assert.equal(error.status, 422);
          assert.match(error.message, /six consecutive monthly observations/i);
          return true;
        },
      );
    });

    it("surfaces HTTP 503 unavailable model detail clearly", async () => {
      globalThis.fetch = async () =>
        new Response(
          JSON.stringify({
            detail: "Production prediction model is unavailable.",
          }),
          {
            status: 503,
            headers: { "Content-Type": "application/json" },
          },
        );

      await assert.rejects(
        () => predictNextMonth(sampleRequest()),
        (error) => {
          assert.ok(error instanceof ApiError);
          assert.equal(error.kind, "unavailable");
          assert.equal(error.status, 503);
          assert.equal(
            error.message,
            "Production prediction model is unavailable.",
          );
          return true;
        },
      );
    });

    it("returns parsed PredictionResponse on successful submission", async () => {
      const expected = {
        game_name: "Example Game",
        input_month: "2026-04",
        prediction_month: "2026-05",
        predicted_avg_ccu: 158.42,
        consecutive_history_months: 6,
      };

      let receivedUrl = "";
      let receivedMethod = "";
      let receivedBody = "";
      globalThis.fetch = async (url, init) => {
        receivedUrl = String(url);
        receivedMethod = init?.method ?? "";
        receivedBody = String(init?.body ?? "");
        return new Response(JSON.stringify(expected), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      };

      const result = await predictNextMonth(sampleRequest());
      assert.equal(receivedUrl, "http://localhost:8000/api/predict");
      assert.equal(receivedMethod, "POST");
      assert.deepEqual(JSON.parse(receivedBody), sampleRequest());
      assert.deepEqual(result, expected);
    });

    it("checks backend health endpoint", async () => {
      globalThis.fetch = async () =>
        new Response(JSON.stringify({ status: "ok" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      const health = await checkApiHealth();
      assert.deepEqual(health, { status: "ok" });
    });
  });
});
