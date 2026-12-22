import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { withFrontendModules } from "./vite-loader.mjs";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function sampleOverviewPayload() {
  return {
    dataset_statistics: {
      consecutive_monthly_pairs: 590531,
      distinct_games_with_pairs: 6649,
      input_month_min: "2012-07",
      input_month_max: "2025-08",
      target_month_min: "2012-08",
      target_month_max: "2025-09",
      raw_monthly_observations: 612265,
      raw_monthly_distinct_games: 6729,
      dataset1_unique_games: 125855,
      monthly_games_matching_dataset1: 6372,
      monthly_games_without_dataset1_match: 357,
      genuine_zero_target_rows: 686,
    },
    ccu_distribution: {
      count: 590531,
      zero_count: 686,
      zero_percent: 0.116,
      mean: 606.77,
      median: 11.4,
      percentile_25: 2.81,
      percentile_75: 63.65,
      iqr: 60.84,
      percentile_95: 964.62,
      percentile_99: 9815.41,
      maximum: 1584886.77,
      raw_skewness: 66.67,
      log1p_skewness: 0.93,
    },
    monthly_activity: [
      {
        month: "2012-08",
        observed_games: 860,
        pair_count: 860,
        mean_target_ccu: 400.88,
        median_target_ccu: 12.88,
      },
      {
        month: "2025-09",
        observed_games: 3697,
        pair_count: 3697,
        mean_target_ccu: 899.05,
        median_target_ccu: 16.51,
      },
    ],
    chronological_splits: [
      {
        split: "training",
        target_month_start: null,
        target_month_end: "2023-09",
        row_count: 451062,
        game_count: 6281,
      },
      {
        split: "validation",
        target_month_start: "2023-10",
        target_month_end: "2024-09",
        row_count: 45298,
        game_count: 3996,
      },
      {
        split: "test",
        target_month_start: "2024-10",
        target_month_end: "2025-09",
        row_count: 42375,
        game_count: 3817,
      },
    ],
    production_model: {
      model_name: "Extra Trees",
      feature_configuration: "core_prediction_seasonality",
      feature_count: 9,
      feature_columns: [
        "input_avg_players",
        "lag_1_avg_players",
        "change_1m",
        "pct_change_1m",
        "mean_avg_players_2m",
        "mean_avg_players_3m",
        "trend_avg_players_3m",
        "prediction_month_sin",
        "prediction_month_cos",
      ],
      target_transformation: "log1p",
      minimum_history_months: 6,
      training_row_count: 496360,
    },
    warnings: [],
  };
}

await withFrontendModules(
  [
    "/src/lib/api.ts",
    "/src/components/OverviewCharts.tsx",
    "/src/pages/OverviewPage.tsx",
  ],
  async (apiModule, chartsModule, overviewPageModule) => {
    const { ApiError, fetchOverview } = apiModule;
    const { ChronologicalSplitsChart, MonthlyActivityChart } = chartsModule;
    const { OverviewPage } = overviewPageModule;

    describe("Overview API helper", () => {
      it("parses valid OverviewResponse from GET /api/overview", async () => {
        const expected = sampleOverviewPayload();
        globalThis.fetch = async (url, init) => {
          assert.equal(String(url), "http://localhost:8000/api/overview");
          assert.equal(init?.method, "GET");
          return new Response(JSON.stringify(expected), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        };

        const result = await fetchOverview();
        assert.equal(
          result.dataset_statistics?.consecutive_monthly_pairs,
          590531,
        );
        assert.equal(result.monthly_activity.length, 2);
        assert.equal(result.chronological_splits.length, 3);
        assert.equal(result.production_model?.feature_count, 9);
      });

      it("surfaces network error and rejects malformed overview payload", async () => {
        globalThis.fetch = async () => {
          throw new TypeError("Failed to fetch");
        };

        await assert.rejects(
          () => fetchOverview(),
          (error) => {
            assert.ok(error instanceof ApiError);
            assert.equal(error.kind, "network");
            return true;
          },
        );

        globalThis.fetch = async () =>
          new Response(JSON.stringify({ unexpected: true }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });

        await assert.rejects(
          () => fetchOverview(),
          (error) => {
            assert.ok(error instanceof ApiError);
            assert.equal(error.kind, "invalid_response");
            return true;
          },
        );
      });
    });

    describe("Overview charts and page", () => {
      it("renders MonthlyActivityChart and ChronologicalSplitsChart with real data and empty states", () => {
        const payload = sampleOverviewPayload();
        const activityHtml = renderToStaticMarkup(
          createElement(MonthlyActivityChart, {
            activity: payload.monthly_activity,
            loading: false,
          }),
        );
        assert.match(activityHtml, /Median CCU/);
        assert.match(activityHtml, /Mean CCU/);
        assert.match(activityHtml, /Observed games/);
        assert.match(activityHtml, /2012-08 – 2025-09/);
        assert.match(activityHtml, /Peak 17/);

        const emptyActivityHtml = renderToStaticMarkup(
          createElement(MonthlyActivityChart, {
            activity: [],
            loading: false,
          }),
        );
        assert.match(emptyActivityHtml, /Monthly activity data is unavailable/);

        const splitsHtml = renderToStaticMarkup(
          createElement(ChronologicalSplitsChart, {
            splits: payload.chronological_splits,
            loading: false,
          }),
        );
        assert.match(splitsHtml, /Training/);
        assert.match(splitsHtml, /Through 2023-09/);
        assert.match(splitsHtml, /2023-10 – 2024-09/);
        assert.match(splitsHtml, /2024-10 – 2025-09/);
        assert.match(splitsHtml, /451,062 rows/);
        assert.match(splitsHtml, /do not represent model accuracy/i);
        assert.match(splitsHtml, /Chronological order/);
      });

      it("renders OverviewPage with capabilities, verified dataset KPIs, funnel, splits, and all API endpoints", () => {
        const html = renderToStaticMarkup(createElement(OverviewPage));
        assert.match(html, /Next-Month CCU Forecasting/);
        assert.match(html, /Similar Game Comparison/);
        assert.match(html, /tags 50%/);
        assert.match(html, /genres 30%/);
        assert.match(html, /categories 20%/);
        assert.match(
          html,
          /Weighted Jaccard weights: tags 50%, genres 30%, categories 20%/,
        );
        assert.match(html, /6,342/);
        assert.match(html, /6,372 \/ 6,729/);
        assert.match(html, /125,854/);
        assert.match(html, /125,855/);
        assert.match(html, /538,735/);
        assert.match(html, /612,265/);
        assert.match(html, /590,531/);
        assert.match(html, /−21,734 gaps &amp; terminal rows/);
        assert.match(html, /−51,796 short-history pairs/);
        assert.match(html, /51,796 paired examples/);
        assert.match(html, /Jul 2012 – Sep 2025/);
        assert.match(html, /451,062/);
        assert.match(html, /45,298/);
        assert.match(html, /496,360/);
        assert.match(html, /42,375/);
        assert.match(html, /http:\/\/localhost:8000\/api\/health/);
        assert.match(html, /http:\/\/localhost:8000\/api\/overview/);
        assert.match(html, /http:\/\/localhost:8000\/api\/analysis/);
        assert.match(html, /http:\/\/localhost:8000\/api\/predict/);
        assert.match(html, /http:\/\/localhost:8000\/api\/games\/metadata-options/);
        assert.match(html, /http:\/\/localhost:8000\/api\/recommendations\/profile/);
        assert.match(html, /http:\/\/localhost:8000\/api\/games\/search/);
        assert.match(
          html,
          /http:\/\/localhost:8000\/api\/games\/\{app_id\}\/recommendations/,
        );
        assert.match(html, /src\/steam_ccu\/api\.py/);
        assert.doesNotMatch(html, /launch_advisor/);
        assert.match(html, /Chronological dataset splits/);
      });
    });
  },
);
