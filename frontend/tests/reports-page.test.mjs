import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { withFrontendModules } from "./vite-loader.mjs";

const originalSessionStorage = globalThis.sessionStorage;

afterEach(() => {
  if (originalSessionStorage === undefined) {
    delete globalThis.sessionStorage;
  } else {
    globalThis.sessionStorage = originalSessionStorage;
  }
});

function makeStorage(initial) {
  const map = new Map(Object.entries(initial));
  return {
    getItem(key) {
      return map.has(key) ? map.get(key) : null;
    },
    setItem(key, value) {
      map.set(key, String(value));
    },
    removeItem(key) {
      map.delete(key);
    },
  };
}

function makeForecast(nowIso) {
  return {
    request: {
      game_name: "Hades",
      observations: [
        { month: "2025-11", avg_players: 1000 },
        { month: "2025-12", avg_players: 1100 },
        { month: "2026-01", avg_players: 1050 },
        { month: "2026-02", avg_players: 1150 },
        { month: "2026-03", avg_players: 1200 },
        { month: "2026-04", avg_players: 1250 },
      ],
    },
    response: {
      game_name: "Hades",
      input_month: "2026-04",
      prediction_month: "2026-05",
      predicted_avg_ccu: 1298.5,
      consecutive_history_months: 6,
    },
    generatedAt: nowIso,
  };
}

function makeProfileRecommendation(nowIso) {
  return {
    kind: "profile",
    generatedAt: nowIso,
    response: {
      input_profile: {
        game_name: "Starlight Frontier",
        launch_date: "2025-01-15",
        price: 14.99,
        genres: ["Action", "Indie"],
        categories: ["Single-player"],
        tags: ["Roguelike"],
        monthly_ccu: [
          { month: "2025-01", avg_players: 120 },
          { month: "2025-02", avg_players: 0 },
          { month: "2025-03", avg_players: 140 },
          { month: "2025-04", avg_players: 150 },
          { month: "2025-05", avg_players: 160 },
          { month: "2025-06", avg_players: 170 },
        ],
      },
      comparison_period: "6m",
      recommendations: [
        {
          app_id: 200,
          name: "Dead Cells",
          release_date: "2018-08-06",
          price: 24.99,
          genres: ["Action", "Indie"],
          categories: ["Single-player"],
          tags: ["Roguelike"],
          has_ccu_history: true,
          similarity_score: 0.9,
          shared_genres: ["Action", "Indie"],
          shared_categories: ["Single-player"],
          shared_tags: ["Roguelike"],
          missing_from_recommended_genres: [],
          missing_from_recommended_categories: [],
          missing_from_recommended_tags: [],
          extra_in_recommended_genres: [],
          extra_in_recommended_categories: [],
          extra_in_recommended_tags: [],
          price_comparison: {
            input_price: 14.99,
            recommended_price: 24.99,
            difference: 10,
            direction: "higher",
          },
          launch_date_comparison: {
            input_launch_date: "2025-01-15",
            recommended_launch_date: "2018-08-06",
            difference_months: -77,
            difference_days: -2354,
            relation: "earlier",
          },
          explanation: "Shared genres: Action, Indie",
          ccu_history: [{ month: "2018-08", avg_players: 900 }],
        },
      ],
      ccu_comparison: {
        months: ["2018-08"],
        series: [
          {
            app_id: 200,
            name: "Dead Cells",
            role: "recommended",
            has_ccu_history: true,
            observed_months: 1,
            values: [900],
          },
        ],
      },
      lifecycle_ccu_comparison: {
        period: "6m",
        month_offsets: [0, 1, 2, 3, 4, 5],
        client_month_count: 6,
        all_recommended_common_max_offset: null,
        coverage_note: "Aligned from launch month (M+0) through M+5.",
        series: [
          {
            app_id: -1,
            name: "Starlight Frontier",
            role: "client",
            release_date: "2025-01-15",
            has_ccu_history: true,
            has_release_date: true,
            observed_months: 6,
            skipped_pre_launch_months: 0,
            values: [120, 0, 140, 150, 160, 170],
          },
          {
            app_id: 200,
            name: "Dead Cells",
            role: "recommended",
            release_date: "2018-08-06",
            has_ccu_history: true,
            has_release_date: true,
            observed_months: 1,
            skipped_pre_launch_months: 0,
            values: [900, null, null, null, null, null],
          },
        ],
      },
      warnings: [],
    },
  };
}

await withFrontendModules(
  [
    "/src/pages/ReportsPage.tsx",
    "/src/context/WorkspaceResultsContext.tsx",
    "/src/context/workspace-results-context.ts",
  ],
  async (reportsPageModule, providerModule, ctxModule) => {
    const { ReportsPage } = reportsPageModule;
    const { WorkspaceResultsProvider } = providerModule;
    const { WORKSPACE_RESULTS_STORAGE_KEY } = ctxModule;

    function renderReports() {
      return renderToStaticMarkup(
        createElement(
          MemoryRouter,
          null,
          createElement(
            WorkspaceResultsProvider,
            null,
            createElement(ReportsPage),
          ),
        ),
      );
    }

    describe("ReportsPage combined report rendering", () => {
      it("renders empty states with links to /predict and /recommendations when no results exist", () => {
        const html = renderReports();

        assert.match(html, /1\. Next-month Forecast/);
        assert.match(html, /2\. Game Comparison Analysis/);
        assert.match(html, /Combined Analysis Report/);
        assert.match(html, /No forecast yet/);
        assert.match(html, /No comparison yet/);
        assert.match(html, /href="\/predict"/);
        assert.match(html, /href="\/recommendations"/);
        assert.match(html, /disabled=""[^>]*>Generate<\/button>/);
        assert.match(html, /disabled=""[^>]*>Download<\/button>/);
      });

      it("renders both saved forecast and profile recommendation summaries for one combined export", () => {
        const nowIso = new Date().toISOString();
        globalThis.sessionStorage = makeStorage({
          [WORKSPACE_RESULTS_STORAGE_KEY]: JSON.stringify({
            forecast: makeForecast(nowIso),
            recommendation: makeProfileRecommendation(nowIso),
          }),
        });

        const html = renderReports();

        assert.match(html, /Both sections ready/);
        assert.match(html, /Hades/);
        assert.match(html, /April 2026 \(2026-04\)/);
        assert.match(html, /May 2026 \(2026-05\)/);
        assert.match(html, /1,298\.5/);
        assert.match(html, /Starlight Frontier/);
        assert.match(html, /2025-01-15/);
        assert.match(html, /\$14\.99/);
        assert.match(html, /First 6 months/);
        assert.match(html, /6m aligned/);
        assert.match(html, /1 recommendation/);
        assert.match(html, /Markdown \(\.md\)/);
        assert.match(html, /CSV \(\.csv\)/);
        assert.match(html, /JSON \(\.json\)/);
        assert.doesNotMatch(html, /Section availability/);
      });

      it("clearly discloses when only recommendation or only forecast results exist", () => {
        const nowIso = new Date().toISOString();

        globalThis.sessionStorage = makeStorage({
          [WORKSPACE_RESULTS_STORAGE_KEY]: JSON.stringify({
            forecast: null,
            recommendation: makeProfileRecommendation(nowIso),
          }),
        });
        const recOnlyHtml = renderReports();
        assert.match(recOnlyHtml, /Partial report ready/);
        assert.match(
          recOnlyHtml,
          /Next-Month CCU Forecast section is not yet available/,
        );
        assert.match(recOnlyHtml, /Starlight Frontier/);
        assert.match(recOnlyHtml, /href="\/predict"/);

        globalThis.sessionStorage = makeStorage({
          [WORKSPACE_RESULTS_STORAGE_KEY]: JSON.stringify({
            forecast: makeForecast(nowIso),
            recommendation: null,
          }),
        });
        const forecastOnlyHtml = renderReports();
        assert.match(forecastOnlyHtml, /Partial report ready/);
        assert.match(
          forecastOnlyHtml,
          /Game Comparison Analysis section is not yet available/,
        );
        assert.match(forecastOnlyHtml, /Hades/);
        assert.match(forecastOnlyHtml, /href="\/recommendations"/);
        assert.match(forecastOnlyHtml, /Go to Game Comparison/);
      });

      it("does not clear saved forecast or comparison results when rendering reports", () => {
        const nowIso = new Date().toISOString();
        const initialJson = JSON.stringify({
          forecast: makeForecast(nowIso),
          recommendation: makeProfileRecommendation(nowIso),
        });
        const storage = makeStorage({
          [WORKSPACE_RESULTS_STORAGE_KEY]: initialJson,
        });
        globalThis.sessionStorage = storage;

        renderReports();

        const rawAfter = storage.getItem(WORKSPACE_RESULTS_STORAGE_KEY);
        assert.ok(rawAfter);
        const parsedAfter = JSON.parse(rawAfter);
        assert.equal(parsedAfter.forecast.response.predicted_avg_ccu, 1298.5);
        assert.equal(parsedAfter.recommendation.kind, "profile");
        assert.equal(
          parsedAfter.recommendation.response.input_profile.game_name,
          "Starlight Frontier",
        );
      });

      it("restores a generated report preview from sessionStorage across remounts and refreshes", () => {
        const nowIso = new Date().toISOString();
        globalThis.sessionStorage = makeStorage({
          [WORKSPACE_RESULTS_STORAGE_KEY]: JSON.stringify({
            forecast: makeForecast(nowIso),
            recommendation: makeProfileRecommendation(nowIso),
          }),
          "steam-launch-advisor:report-preview:v1": JSON.stringify({
            previewActive: true,
            reportFormat: "json",
            exportedAt: nowIso,
          }),
        });

        const html = renderReports();
        assert.match(html, /Preview ready/);
        assert.match(html, /Persisted in browser session/);
        assert.match(html, /steam-launch-advisor-report-hades-.*\.json/);
        assert.doesNotMatch(html, /disabled=""[^>]*>Download<\/button>/);
      });
    });
  },
);
