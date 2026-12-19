import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { withFrontendModules } from "./vite-loader.mjs";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function sampleAnalysisPayload() {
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
    training_eligibility: {
      raw_monthly_observations: 612265,
      valid_average_observations: 612265,
      games_with_valid_observations: 6729,
      inputs_meeting_min_history: 496360,
      inputs_below_min_history: 94171,
      eligible_training_examples: 590531,
      unique_training_games: 6649,
      genuine_zero_targets: 686,
      metadata_matched_games: 6372,
      games_without_metadata_match: 357,
      internal_missing_next_month_gaps: 15085,
      terminal_observations_without_next_month: 6649,
      duplicate_appid_month_groups: 0,
      invalid_monthly_appid_rows: 0,
      invalid_month_rows: 0,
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
    ccu_groups: [
      {
        group: "Low",
        boundary: "0 <= input_ccu < 10",
        row_count: 42000,
        input_ccu_min: 0.0,
        input_ccu_max: 9.99,
        target_mean: 4.1,
        target_median: 2.4,
        target_p25: 1.1,
        target_p75: 4.8,
        analysis_split: "Test",
      },
      {
        group: "Medium",
        boundary: "10 <= input_ccu < 100",
        row_count: 25000,
        input_ccu_min: 10.0,
        input_ccu_max: 99.99,
        target_mean: 35.2,
        target_median: 28.4,
        target_p25: 18.0,
        target_p75: 46.5,
        analysis_split: "Test",
      },
      {
        group: "High",
        boundary: "input_ccu >= 100",
        row_count: 15644,
        input_ccu_min: 100.0,
        input_ccu_max: 785000.0,
        target_mean: 2950.4,
        target_median: 420.0,
        target_p25: 180.0,
        target_p75: 1300.0,
        analysis_split: "Test",
      },
    ],
    missingness: [
      {
        feature: "price_usd",
        missing_count: 48200,
        missing_percent: 8.16,
        dtype: "float64",
      },
      {
        feature: "lag_1m",
        missing_count: 0,
        missing_percent: 0.0,
        dtype: "float64",
      },
    ],
    row_retention: [
      {
        scenario: "Core history only (6 consecutive months)",
        rows_available: 496360,
        percent_of_dataset: 84.05,
        rows_not_available: 94171,
      },
    ],
    monthly_activity: [
      {
        month: "2024-10",
        observed_games: 3510,
        pair_count: 3510,
        mean_target_ccu: 710.2,
        median_target_ccu: 14.2,
      },
      {
        month: "2025-09",
        observed_games: 3697,
        pair_count: 3697,
        mean_target_ccu: 899.05,
        median_target_ccu: 16.51,
      },
    ],
    calendar_seasonality: [
      {
        month_number: 1,
        month_label: "Jan",
        years_observed: 13,
        avg_observed_games: 2450.5,
        mean_of_monthly_means: 540.1,
        mean_of_monthly_medians: 13.8,
      },
      {
        month_number: 12,
        month_label: "Dec",
        years_observed: 13,
        avg_observed_games: 2610.0,
        mean_of_monthly_means: 680.4,
        mean_of_monthly_medians: 16.2,
      },
    ],
    feature_correlations: [
      {
        feature: "lag_1m",
        pair_count: 590531,
        pearson_with_target: 0.941,
        spearman_with_target: 0.972,
        analysis_split: "Training only",
      },
      {
        feature: "game_age_months",
        pair_count: 468955,
        pearson_with_target: 0.009,
        spearman_with_target: 0.089,
        analysis_split: "Training only",
      },
    ],
    chronological_splits: [
      {
        split: "Train",
        target_month_start: "2012-08",
        target_month_end: "2021-12",
        row_count: 373712,
        game_count: 6100,
      },
      {
        split: "Validation",
        target_month_start: "2022-01",
        target_month_end: "2023-12",
        row_count: 134175,
        game_count: 6320,
      },
      {
        split: "Test",
        target_month_start: "2024-01",
        target_month_end: "2025-09",
        row_count: 82644,
        game_count: 6500,
      },
    ],
    production_model: {
      model_name: "Extra Trees",
      feature_configuration: "core_prediction_seasonality",
      feature_count: 23,
      feature_columns: ["avg_players", "lag_1m", "month_sin", "month_cos"],
      target_transformation: "log1p",
      minimum_history_months: 6,
      training_row_count: 496360,
    },
    experimental_evaluations: [
      {
        experiment_source: "Metadata Experiments (price_f2p baseline)",
        model_name: "Extra Trees",
        feature_configuration: "core_plus_price_f2p",
        target_transformation: "log1p",
        split: "Test",
        cohort: "Matched-metadata subset with valid price",
        row_count: 40633,
        mae: 107.99,
        rmse: 1580.42,
        r2: 0.9124,
        median_absolute_error: 2.16,
      },
    ],
    feature_importance: [
      {
        feature: "avg_players",
        importance: 0.612,
        model_name: "Extra Trees",
        feature_configuration: "core_plus_price_f2p",
        target_transformation: "log1p",
        experiment_source: "Metadata Experiments (price_f2p baseline)",
      },
      {
        feature: "lag_1m",
        importance: 0.214,
        model_name: "Extra Trees",
        feature_configuration: "core_plus_price_f2p",
        target_transformation: "log1p",
        experiment_source: "Metadata Experiments (price_f2p baseline)",
      },
    ],
    ccu_group_errors: [
      {
        experiment_source: "Metadata Experiments (price_f2p baseline)",
        model_name: "Extra Trees",
        feature_configuration: "core_plus_price_f2p",
        target_transformation: "log1p",
        split: "Test",
        cohort: "Matched-metadata subset",
        ccu_group: "Low",
        boundary: "0 <= input_ccu < 10",
        row_count: 19200,
        mae: 1.84,
        rmse: 4.92,
        r2: 0.6512,
        median_absolute_error: 0.72,
      },
    ],
    prediction_comparison: {
      experiment_source: "Metadata Experiments (price_f2p baseline)",
      model_name: "Extra Trees",
      target_transformation: "log1p",
      split: "Test",
      cohort: "Matched-metadata test rows",
      total_observations: 40633,
      mean_residual: -41.5,
      median_residual: -0.18,
      p10_residual: -32.4,
      p25_residual: -2.4,
      p75_residual: 1.9,
      p90_residual: 28.6,
      mae: 107.99,
      median_absolute_error: 2.16,
      monthly_series: [
        {
          month: "2024-01",
          observation_count: 3200,
          mean_actual_ccu: 590.2,
          mean_predicted_ccu: 545.8,
          median_actual_ccu: 14.1,
          median_predicted_ccu: 13.8,
          mae: 98.4,
          median_absolute_error: 2.05,
        },
        {
          month: "2025-09",
          observation_count: 3500,
          mean_actual_ccu: 720.4,
          mean_predicted_ccu: 682.1,
          median_actual_ccu: 15.9,
          median_predicted_ccu: 15.5,
          mae: 112.1,
          median_absolute_error: 2.24,
        },
      ],
      ccu_bands: [
        {
          band: "10 <= CCU < 100",
          observation_count: 12100,
          mean_actual_ccu: 34.5,
          mean_predicted_ccu: 32.9,
          median_actual_ccu: 27.8,
          median_predicted_ccu: 26.9,
          mae: 7.4,
          median_absolute_error: 3.1,
        },
      ],
      residual_buckets: [
        {
          bucket: "-1 <= residual < +1",
          observation_count: 18500,
          share_percent: 45.5,
        },
        {
          bucket: "+1 <= residual < +10",
          observation_count: 9100,
          share_percent: 22.4,
        },
      ],
    },
    warnings: ["Sample warning: evaluation metrics belong to saved baseline runs."],
  };
}

describe("Data analysis API client", () => {
  it("parses a valid /api/analysis payload", async () => {
    const sample = sampleAnalysisPayload();
    globalThis.fetch = async (url) => {
      assert.match(String(url), /\/api\/analysis$/);
      return new Response(JSON.stringify(sample), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    };

    await withFrontendModules(["/src/lib/api.ts"], async (api) => {
      const result = await api.fetchAnalysis();
      assert.equal(result.dataset_statistics?.consecutive_monthly_pairs, 590531);
      assert.equal(result.calendar_seasonality.length, 2);
      assert.equal(result.prediction_comparison?.total_observations, 40633);
    });
  });

  it("throws ApiError on network errors and malformed payloads", async () => {
    await withFrontendModules(["/src/lib/api.ts"], async (api) => {
      globalThis.fetch = async () => {
        throw new TypeError("Failed to fetch");
      };

      await assert.rejects(
        () => api.fetchAnalysis(),
        (err) => err instanceof api.ApiError && err.kind === "network",
      );

      globalThis.fetch = async () =>
        new Response(JSON.stringify({ unexpected: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      await assert.rejects(
        () => api.fetchAnalysis(),
        (err) => err instanceof api.ApiError && err.kind === "invalid_response",
      );
    });
  });
});

describe("Analysis charts and page rendering", () => {
  it("renders all five analysis charts with populated data and handles empty states", async () => {
    const sample = sampleAnalysisPayload();

    await withFrontendModules(
      ["/src/components/AnalysisCharts.tsx"],
      async (charts) => {
        const distMarkup = renderToStaticMarkup(
          createElement(charts.CcuDistributionChart, {
            distribution: sample.ccu_distribution,
            groups: sample.ccu_groups,
          }),
        );
        assert.match(distMarkup, /quantile scale/i);
        assert.match(distMarkup, /66\.67/);

      const seasonMarkup = renderToStaticMarkup(
        createElement(charts.CalendarSeasonalityChart, {
          seasonality: sample.calendar_seasonality,
        }),
      );
      assert.match(seasonMarkup, /Jan/);
      assert.match(seasonMarkup, /Dec/);

        const impMarkup = renderToStaticMarkup(
          createElement(charts.FeatureImportanceChart, {
            items: sample.feature_importance,
          }),
        );
        assert.match(impMarkup, /avg_players/);
        assert.match(impMarkup, /61\.20%/);

        const actualMarkup = renderToStaticMarkup(
          createElement(charts.ActualVsPredictedChart, {
            comparison: sample.prediction_comparison,
          }),
        );
        assert.match(actualMarkup, /Jan 24/);
        assert.match(actualMarkup, /Sep 25/);
        assert.match(actualMarkup, /Median/i);

      const residMarkup = renderToStaticMarkup(
        createElement(charts.ResidualBucketsChart, {
          comparison: sample.prediction_comparison,
        }),
      );
      assert.match(residMarkup, /-1 &lt;= residual &lt; \+1/);

        const emptyMarkup = renderToStaticMarkup(
          createElement(charts.ActualVsPredictedChart, { comparison: null }),
        );
        assert.match(emptyMarkup, /unavailable/i);
      },
    );
  });

  it("renders all six redesigned AnalysisPage sections with verified caveats and empty-section resilience", async () => {
    const sample = sampleAnalysisPayload();

    await withFrontendModules(["/src/pages/AnalysisPage.tsx"], async (page) => {
      const loadingMarkup = renderToStaticMarkup(
        createElement(page.AnalysisPage),
      );
      assert.match(loadingMarkup, /Loading precomputed analysis artifacts/);
      assert.match(loadingMarkup, /\/api\/analysis/);

      const tabs = [
        {
          view: "understanding",
          expected: /Dataset sources &amp; cohort definitions/,
        },
        {
          view: "preprocessing",
          expected: /Feature missingness audit \(590,531 adjacent pairs\)/,
        },
        {
          view: "eda",
          expected: /Calendar-month seasonal profile/,
        },
        {
          view: "features",
          expected: /Target correlation diagnostics \(not feature importance\)/,
        },
        {
          view: "preparation",
          expected: /Cohort split comparison/,
        },
        {
          view: "evaluation",
          expected: /Experimental price_f2p baseline — metadata-matched test subset \(40,633 of 42,375 rows\)/,
        },
      ];

      for (const tab of tabs) {
        const html = renderToStaticMarkup(
          createElement(page.AnalysisPage, {
            initialData: sample,
            initialView: tab.view,
          }),
        );
        assert.match(html, tab.expected);
        assert.match(html, /Backend notices \(1\)/);
        assert.match(html, /1\. Data Understanding/);
        assert.match(html, /2\. Data Preprocessing/);
        assert.match(html, /3\. Exploratory Data Analysis/);
        assert.match(html, /4\. Feature Engineering/);
        assert.match(html, /5\. Dataset Preparation/);
        assert.match(html, /6\. Model Evaluation/);
      }

      const featuresHtml = renderToStaticMarkup(
        createElement(page.AnalysisPage, {
          initialData: sample,
          initialView: "features",
        }),
      );
      assert.match(featuresHtml, /lag_1m/);
      assert.match(featuresHtml, /omitted from this table because listed-date anomalies/);
      assert.doesNotMatch(featuresHtml, /Experimental feature importance/i);
      assert.doesNotMatch(featuresHtml, /61\.20%/);

      const prepHtml = renderToStaticMarkup(
        createElement(page.AnalysisPage, {
          initialData: sample,
          initialView: "preparation",
        }),
      );
      assert.match(prepHtml, /497,664/);
      assert.match(prepHtml, /47,743/);
      assert.match(prepHtml, /45,124/);
      assert.match(prepHtml, /451,062/);
      assert.match(prepHtml, /45,298/);
      assert.match(prepHtml, /42,375/);

      const evalHtml = renderToStaticMarkup(
        createElement(page.AnalysisPage, {
          initialData: sample,
          initialView: "evaluation",
        }),
      );
      assert.match(evalHtml, /Not the deployed production model/);
      assert.doesNotMatch(evalHtml, /held-out test metrics are not available/i);
      assert.doesNotMatch(evalHtml, /Extra Trees/);
      assert.doesNotMatch(evalHtml, /log1p/);
      assert.doesNotMatch(evalHtml, /Persistence/);

      const nullMarkup = renderToStaticMarkup(
        createElement(page.AnalysisPage, {
          initialData: {
            dataset_statistics: null,
            training_eligibility: null,
            ccu_distribution: null,
            ccu_groups: [],
            missingness: [],
            row_retention: [],
            monthly_activity: [],
            calendar_seasonality: [],
            feature_correlations: [],
            chronological_splits: [],
            production_model: null,
            experimental_evaluations: [],
            feature_importance: [],
            ccu_group_errors: [],
            prediction_comparison: null,
            warnings: [],
          },
          initialView: "understanding",
        }),
      );
      assert.match(nullMarkup, /Dataset cohort summary is currently unavailable/);
    });
  });
});
