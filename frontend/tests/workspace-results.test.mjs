import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { withFrontendModules } from "./vite-loader.mjs";

const originalSessionStorage = globalThis.sessionStorage;

afterEach(() => {
  if (originalSessionStorage === undefined) {
    delete globalThis.sessionStorage;
  } else {
    globalThis.sessionStorage = originalSessionStorage;
  }
});

function makeMemoryStorage() {
  const store = new Map();
  return {
    getItem(key) {
      return store.has(key) ? store.get(key) : null;
    },
    setItem(key, value) {
      store.set(key, String(value));
    },
    removeItem(key) {
      store.delete(key);
    },
  };
}

function sampleForecast(generatedAt) {
  return {
    request: {
      game_name: "Starlight Tactical",
      observations: [
        { month: "2025-11", avg_players: 100 },
        { month: "2025-12", avg_players: 120 },
        { month: "2026-01", avg_players: 110 },
        { month: "2026-02", avg_players: 130 },
        { month: "2026-03", avg_players: 140 },
        { month: "2026-04", avg_players: 150 },
      ],
    },
    response: {
      game_name: "Starlight Tactical",
      input_month: "2026-04",
      prediction_month: "2026-05",
      predicted_avg_ccu: 156.25,
      consecutive_history_months: 6,
    },
    generatedAt,
  };
}

function sampleRecommendation(generatedAt) {
  return {
    response: {
      selected_game: {
        app_id: 100,
        name: "Starlight Tactical",
        genres: ["Strategy"],
        categories: ["Single-player"],
        tags: ["Tactical", "Sci-Fi"],
        has_ccu_history: true,
      },
      recommendations: [
        {
          app_id: 101,
          name: "Orbital Command",
          genres: ["Strategy"],
          categories: ["Single-player"],
          tags: ["Tactical"],
          has_ccu_history: true,
          similarity_score: 0.75,
          shared_genres: ["Strategy"],
          shared_categories: ["Single-player"],
          shared_tags: ["Tactical"],
          explanation: "Shared genres: Strategy",
          ccu_history: [{ month: "2026-01", avg_players: 200 }],
        },
      ],
      selected_ccu_history: [{ month: "2026-01", avg_players: 0 }],
      ccu_comparison: {
        months: ["2025-12", "2026-01"],
        series: [
          {
            app_id: 100,
            name: "Starlight Tactical",
            role: "selected",
            has_ccu_history: true,
            observed_months: 1,
            values: [null, 0],
          },
          {
            app_id: 101,
            name: "Orbital Command",
            role: "recommended",
            has_ccu_history: true,
            observed_months: 1,
            values: [null, 200],
          },
        ],
      },
      warnings: [],
    },
    generatedAt,
  };
}

await withFrontendModules(
  ["/src/context/workspace-results-context.ts"],
  async (ctxModule) => {
    const {
      WORKSPACE_RESULTS_STORAGE_KEY,
      WORKSPACE_RESULTS_TTL_MS,
      parseStoredSnapshot,
      readStoredWorkspaceResults,
      writeStoredWorkspaceResults,
    } = ctxModule;

    describe("WorkspaceResultsContext storage", () => {
      it("parses valid forecast and recommendation snapshots with timestamps", () => {
        const now = Date.parse("2026-12-17T22:00:00.000Z");
        const generatedAt = "2026-12-17T21:45:00.000Z";
        const payload = JSON.stringify({
          forecast: sampleForecast(generatedAt),
          recommendation: sampleRecommendation(generatedAt),
        });

        const parsed = parseStoredSnapshot(payload, now);
        assert.equal(parsed.forecast?.response.predicted_avg_ccu, 156.25);
        assert.equal(parsed.forecast?.request.observations.length, 6);
        assert.equal(
          parsed.recommendation?.response.ccu_comparison.series[0]?.values[0],
          null,
        );
        assert.equal(
          parsed.recommendation?.response.ccu_comparison.series[0]?.values[1],
          0,
        );
      });

      it("discards corrupted JSON, invalid payloads, and expired timestamps", () => {
        const now = Date.parse("2026-12-17T22:00:00.000Z");
        assert.deepEqual(parseStoredSnapshot("{not-json", now), {
          forecast: null,
          recommendation: null,
        });

        const expiredAt = new Date(
          now - WORKSPACE_RESULTS_TTL_MS - 1000,
        ).toISOString();
        const freshAt = new Date(now - 5000).toISOString();

        const mixed = JSON.stringify({
          forecast: sampleForecast(expiredAt),
          recommendation: {
            response: { bad: true },
            generatedAt: freshAt,
          },
        });
        assert.deepEqual(parseStoredSnapshot(mixed, now), {
          forecast: null,
          recommendation: null,
        });
      });

      it("round-trips through sessionStorage and clears corrupted storage safely", () => {
        const storage = makeMemoryStorage();
        globalThis.sessionStorage = storage;

        const nowIso = new Date().toISOString();
        writeStoredWorkspaceResults({
          forecast: sampleForecast(nowIso),
          recommendation: sampleRecommendation(nowIso),
        });

        const loaded = readStoredWorkspaceResults();
        assert.equal(loaded.forecast?.request.game_name, "Starlight Tactical");
        assert.equal(
          loaded.recommendation?.response.selected_game.app_id,
          100,
        );

        storage.setItem(WORKSPACE_RESULTS_STORAGE_KEY, "corrupted");
        const recovered = readStoredWorkspaceResults();
        assert.deepEqual(recovered, { forecast: null, recommendation: null });
        assert.equal(storage.getItem(WORKSPACE_RESULTS_STORAGE_KEY), null);
      });

      it("persists complete profile recommendation results without overwriting an existing forecast", () => {
        const storage = makeMemoryStorage();
        globalThis.sessionStorage = storage;

        const nowIso = new Date().toISOString();
        const forecast = sampleForecast(nowIso);
        const profileRecommendation = {
          kind: "profile",
          generatedAt: nowIso,
          response: {
            input_profile: {
              game_name: "Starlight Tactical",
              launch_date: "2025-01-15",
              price: 14.99,
              genres: ["Strategy", "RPG"],
              categories: ["Single-player"],
              tags: ["Tactical", "Sci-Fi"],
              monthly_ccu: [
                { month: "2025-01", avg_players: 80 },
                { month: "2025-02", avg_players: 0 },
                { month: "2025-03", avg_players: 90 },
                { month: "2025-04", avg_players: 100 },
                { month: "2025-05", avg_players: 110 },
                { month: "2025-06", avg_players: 120 },
              ],
            },
            comparison_period: "6m",
            recommendations: [
              {
                app_id: 101,
                name: "Orbital Command",
                release_date: "2024-01-01",
                price: 9.99,
                genres: ["Strategy", "Indie"],
                categories: ["Single-player"],
                tags: ["Tactical"],
                has_ccu_history: true,
                similarity_score: 0.75,
                shared_genres: ["Strategy"],
                shared_categories: ["Single-player"],
                shared_tags: ["Tactical"],
                missing_from_recommended_genres: ["RPG"],
                missing_from_recommended_categories: [],
                missing_from_recommended_tags: ["Sci-Fi"],
                extra_in_recommended_genres: ["Indie"],
                extra_in_recommended_categories: [],
                extra_in_recommended_tags: [],
                price_comparison: {
                  input_price: 14.99,
                  recommended_price: 9.99,
                  difference: -5,
                  direction: "lower",
                },
                launch_date_comparison: {
                  input_launch_date: "2025-01-15",
                  recommended_launch_date: "2024-01-01",
                  difference_months: -12,
                  difference_days: -380,
                  relation: "earlier",
                },
                explanation: "Shared genres: Strategy",
                ccu_history: [{ month: "2024-01", avg_players: 120 }],
              },
            ],
            ccu_comparison: {
              months: ["2024-01"],
              series: [
                {
                  app_id: 101,
                  name: "Orbital Command",
                  role: "recommended",
                  has_ccu_history: true,
                  observed_months: 1,
                  values: [120],
                },
              ],
            },
            lifecycle_ccu_comparison: {
              period: "6m",
              month_offsets: [0, 1, 2, 3, 4, 5],
              client_month_count: 6,
              all_recommended_common_max_offset: null,
              coverage_note: "Aligned from M+0 to M+5.",
              series: [
                {
                  app_id: -1,
                  name: "Starlight Tactical",
                  role: "client",
                  release_date: "2025-01-15",
                  has_ccu_history: true,
                  has_release_date: true,
                  observed_months: 6,
                  skipped_pre_launch_months: 0,
                  values: [80, 0, 90, 100, 110, 120],
                },
                {
                  app_id: 101,
                  name: "Orbital Command",
                  role: "recommended",
                  release_date: "2024-01-01",
                  has_ccu_history: true,
                  has_release_date: true,
                  observed_months: 2,
                  skipped_pre_launch_months: 0,
                  values: [120, null, 0, null, null, null],
                },
              ],
            },
            warnings: ["Only 1 similar game matched."],
          },
        };

        // First save forecast, then save profile recommendation keeping forecast intact
        writeStoredWorkspaceResults({ forecast, recommendation: null });
        const afterForecast = readStoredWorkspaceResults();
        writeStoredWorkspaceResults({
          ...afterForecast,
          recommendation: profileRecommendation,
        });

        const loaded = readStoredWorkspaceResults();
        assert.equal(loaded.forecast?.response.predicted_avg_ccu, 156.25);
        assert.equal(loaded.recommendation?.kind, "profile");
        assert.equal(
          loaded.recommendation?.response.input_profile.launch_date,
          "2025-01-15",
        );
        assert.equal(
          loaded.recommendation?.response.input_profile.monthly_ccu[1]
            ?.avg_players,
          0,
        );
        assert.deepEqual(
          loaded.recommendation?.response.recommendations[0]
            ?.missing_from_recommended_tags,
          ["Sci-Fi"],
        );
        assert.equal(
          loaded.recommendation?.response.lifecycle_ccu_comparison.series[1]
            ?.values[1],
          null,
        );
        assert.equal(
          loaded.recommendation?.response.lifecycle_ccu_comparison.series[1]
            ?.values[2],
          0,
        );
        assert.equal(
          loaded.recommendation?.response.lifecycle_ccu_comparison.coverage_note,
          "Aligned from M+0 to M+5.",
        );

        // Malformed profile payload is rejected without throwing
        const badProfile = JSON.stringify({
          forecast,
          recommendation: {
            kind: "profile",
            generatedAt: nowIso,
            response: { input_profile: {} },
          },
        });
        const recovered = parseStoredSnapshot(badProfile, Date.now());
        assert.equal(recovered.forecast?.response.predicted_avg_ccu, 156.25);
        assert.equal(recovered.recommendation, null);
      });
    });
  },
);
