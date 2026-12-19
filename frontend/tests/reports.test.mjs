import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { withFrontendModules } from "./vite-loader.mjs";

function parseCsvRows(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') {
        cell += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else if (ch !== "\r") {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows;
}

function sampleForecast() {
  return {
    request: {
      game_name: 'Alpha, "Special"\nEdition',
      observations: [
        { month: "2025-11", avg_players: 0 },
        { month: "2025-12", avg_players: 120.5 },
        { month: "2026-01", avg_players: 130 },
        { month: "2026-02", avg_players: 140 },
        { month: "2026-03", avg_players: 150 },
        { month: "2026-04", avg_players: 160 },
      ],
    },
    response: {
      game_name: 'Alpha, "Special"\nEdition',
      input_month: "2026-04",
      prediction_month: "2026-05",
      predicted_avg_ccu: 172.25,
      consecutive_history_months: 6,
    },
    generatedAt: "2026-12-17T21:30:00.000Z",
  };
}

function sampleRecommendation() {
  return {
    response: {
      selected_game: {
        app_id: 100,
        name: "Starlight, Tactical",
        genres: ["Strategy", "RPG"],
        categories: ["Single-player"],
        tags: ["Tactical", "Sci-Fi"],
        has_ccu_history: true,
      },
      recommendations: [
        {
          app_id: 101,
          name: 'Orbital "Command"',
          genres: ["Strategy"],
          categories: ["Single-player"],
          tags: ["Tactical"],
          has_ccu_history: true,
          similarity_score: 0.8125,
          shared_genres: ["Strategy"],
          shared_categories: ["Single-player"],
          shared_tags: ["Tactical"],
          explanation: 'Shared genres: Strategy; Note: "Line 1"\nLine 2',
          ccu_history: [
            { month: "2025-12", avg_players: 350 },
            { month: "2026-01", avg_players: 400 },
          ],
        },
        {
          app_id: 102,
          name: "Fleet Tactics",
          genres: ["Strategy"],
          categories: [],
          tags: [],
          has_ccu_history: false,
          similarity_score: 0.35,
          shared_genres: ["Strategy"],
          shared_categories: [],
          shared_tags: [],
          explanation: "Shared genres: Strategy",
          ccu_history: [],
        },
      ],
      selected_ccu_history: [{ month: "2026-01", avg_players: 0 }],
      ccu_comparison: {
        months: ["2025-12", "2026-01"],
        series: [
          {
            app_id: 100,
            name: "Starlight, Tactical",
            role: "selected",
            has_ccu_history: true,
            observed_months: 1,
            values: [null, 0],
          },
          {
            app_id: 101,
            name: 'Orbital "Command"',
            role: "recommended",
            has_ccu_history: true,
            observed_months: 2,
            values: [350, 400],
          },
          {
            app_id: 102,
            name: "Fleet Tactics",
            role: "recommended",
            has_ccu_history: false,
            observed_months: 0,
            values: [null, null],
          },
        ],
      },
      warnings: [
        "Conflicting duplicate CCU observations excluded for Starlight, Tactical (AppID 100) in: 2025-11.",
      ],
    },
    generatedAt: "2026-12-17T21:40:00.000Z",
  };
}

await withFrontendModules(["/src/lib/reports.ts"], async (reports) => {
  const {
    buildCombinedReport,
    buildForecastReport,
    buildRecommendationsReport,
    escapeCsvCell,
  } = reports;

  function sampleProfileRecommendation() {
    return {
      kind: "profile",
      generatedAt: "2026-12-17T21:45:00.000Z",
      response: {
        input_profile: {
          game_name: "Starlight Frontier",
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
            similarity_score: 0.72,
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
            ccu_history: [
              { month: "2024-01", avg_players: 120 },
              { month: "2024-03", avg_players: 0 },
            ],
          },
        ],
        ccu_comparison: {
          months: ["2024-01", "2024-03"],
          series: [
            {
              app_id: 101,
              name: "Orbital Command",
              role: "recommended",
              has_ccu_history: true,
              observed_months: 2,
              values: [120, 0],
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
  }

  const exportedAt = "2026-12-17T22:00:00.000Z";

  describe("CSV escaping utility", () => {
    it("escapes commas, quotes, and newlines and preserves 0 vs null", () => {
      assert.equal(escapeCsvCell(null), "");
      assert.equal(escapeCsvCell(undefined), "");
      assert.equal(escapeCsvCell(0), "0");
      assert.equal(escapeCsvCell("plain"), "plain");
      assert.equal(escapeCsvCell("a,b"), '"a,b"');
      assert.equal(escapeCsvCell('say "hi"'), '"say ""hi"""');
      assert.equal(escapeCsvCell("line1\nline2"), '"line1\nline2"');
    });
  });

  describe("Next-month forecast report generation", () => {
    it("builds Markdown with all forecast fields and zero observations preserved", () => {
      const report = buildForecastReport(sampleForecast(), "md", exportedAt);
      assert.equal(report.filename, "next-month-forecast-alpha-special-edition-2026-12-17.md");
      assert.match(report.content, /# Next-Month CCU Forecast Report/);
      assert.match(report.content, /\*\*Input month:\*\* 2026-04/);
      assert.match(report.content, /\*\*Prediction month:\*\* 2026-05/);
      assert.match(report.content, /\*\*Consecutive history months:\*\* 6/);
      assert.match(report.content, /172\.25/);
      assert.match(report.content, /\| 2025-11 \| 0 \|/);
      assert.match(report.content, /2026-12-17T22:00:00\.000Z/);
    });

    it("builds RFC-4180 CSV preserving special characters and zero CCU", () => {
      const report = buildForecastReport(sampleForecast(), "csv", exportedAt);
      assert.equal(report.format, "csv");
      const rows = parseCsvRows(report.content);
      assert.equal(rows.length, 8); // header + 6 observations + 1 forecast
      assert.equal(rows[1]?.[0], "observed_history");
      assert.equal(rows[1]?.[1], 'Alpha, "Special"\nEdition');
      assert.equal(rows[1]?.[2], "2025-11");
      assert.equal(rows[1]?.[3], "0");
      assert.equal(rows[7]?.[0], "forecast");
      assert.equal(rows[7]?.[2], "2026-05");
      assert.equal(rows[7]?.[3], "172.25");
    });

    it("builds structured JSON matching stored request and prediction", () => {
      const report = buildForecastReport(sampleForecast(), "json", exportedAt);
      const parsed = JSON.parse(report.content);
      assert.equal(parsed.report_type, "next_month_forecast");
      assert.equal(parsed.report_generated_at, exportedAt);
      assert.equal(parsed.prediction.predicted_avg_ccu, 172.25);
      assert.equal(parsed.request.observations.length, 6);
    });

    it("throws a clear error when forecast data is unavailable", () => {
      assert.throws(
        () => buildForecastReport(null, "md", exportedAt),
        /No forecast result is available/i,
      );
    });
  });

  describe("Similar-games recommendation report generation", () => {
    it("builds Markdown with warnings, shared metadata, and null vs zero CCU", () => {
      const report = buildRecommendationsReport(
        sampleRecommendation(),
        "md",
        exportedAt,
      );
      assert.equal(
        report.filename,
        "similar-games-starlight-tactical-2026-12-17.md",
      );
      assert.match(report.content, /# Similar-Games Recommendation Report/);
      assert.match(report.content, /## Data & Matching Warnings/);
      assert.match(report.content, /Conflicting duplicate CCU observations/);
      assert.match(report.content, /81\.3%/);
      assert.match(report.content, /\| 2025-12 \| — \| 350 \| — \|/);
      assert.match(report.content, /\| 2026-01 \| 0 \| 400 \| — \|/);
    });

    it("builds CSV keeping missing CCU empty and zero CCU as '0'", () => {
      const report = buildRecommendationsReport(
        sampleRecommendation(),
        "csv",
        exportedAt,
      );
      const rows = parseCsvRows(report.content);
      const header = rows[0];
      const monthIdx = header.indexOf("month");
      const ccuIdx = header.indexOf("avg_ccu");
      const idIdx = header.indexOf("app_id");
      const typeIdx = header.indexOf("record_type");

      const ccuRows = rows.filter((r) => r[typeIdx] === "ccu_comparison");
      assert.equal(ccuRows.length, 6); // 2 months * 3 series

      const decSelected = ccuRows.find(
        (r) => r[idIdx] === "100" && r[monthIdx] === "2025-12",
      );
      const janSelected = ccuRows.find(
        (r) => r[idIdx] === "100" && r[monthIdx] === "2026-01",
      );
      assert.equal(decSelected?.[ccuIdx], "");
      assert.equal(janSelected?.[ccuIdx], "0");

      const warningRows = rows.filter((r) => r[typeIdx] === "warning");
      assert.equal(warningRows.length, 1);
    });

    it("builds structured JSON preserving null vs zero CCU and warnings", () => {
      const report = buildRecommendationsReport(
        sampleRecommendation(),
        "json",
        exportedAt,
      );
      const parsed = JSON.parse(report.content);
      assert.equal(parsed.report_type, "similar_games_recommendations");
      assert.equal(parsed.selected_game.app_id, 100);
      assert.equal(parsed.ccu_comparison.series[0].values[0], null);
      assert.equal(parsed.ccu_comparison.series[0].values[1], 0);
      assert.equal(parsed.warnings.length, 1);
    });

    it("handles missing optional metadata, empty recommendations, and unavailable input", () => {
      const sparseStored = {
        response: {
          selected_game: {
            app_id: 200,
            name: "Empty Metadata",
            genres: [],
            categories: [],
            tags: [],
            has_ccu_history: false,
          },
          recommendations: [],
          selected_ccu_history: [],
          ccu_comparison: { months: [], series: [] },
          warnings: [
            "Empty Metadata has no genres, categories, or tags metadata available for similarity matching.",
          ],
        },
        generatedAt: "2026-12-17T21:50:00.000Z",
      };

      const md = buildRecommendationsReport(sparseStored, "md", exportedAt);
      assert.match(md.content, /\*\*Genres:\*\* None/);
      assert.match(md.content, /No similar games were returned for this title/);
      assert.match(
        md.content,
        /No historical monthly average CCU observations are available/,
      );

      const csv = buildRecommendationsReport(sparseStored, "csv", exportedAt);
      const csvRows = parseCsvRows(csv.content);
      assert.equal(csvRows.length, 3); // header + selected_game + warning

      assert.throws(
        () => buildRecommendationsReport(null, "json", exportedAt),
        /No recommendation result is available/i,
      );
    });
  });

  describe("Combined analysis report generation", () => {
    it("combines forecast and profile recommendation analysis in Markdown, CSV, and JSON", () => {
      const md = buildCombinedReport(
        sampleForecast(),
        sampleProfileRecommendation(),
        "md",
        exportedAt,
      );
      assert.equal(md.kind, "combined");
      assert.match(md.content, /# Steam Game Launch Advisor — Combined Analysis Report/);
      assert.match(md.content, /Report generated at:\*\* 2026-12-17T22:00:00\.000Z/);
      assert.match(md.content, /## 1\. Next-Month CCU Forecast/);
      assert.match(md.content, /## 2\. Game Comparison Analysis/);
      assert.match(md.content, /Starlight Frontier/);
      assert.match(md.content, /Orbital Command \(AppID 101\)/);
      assert.match(md.content, /72\.0%/);
      assert.match(md.content, /Only in your game:\*\* RPG \(Genre\), Sci-Fi \(Tag\)/);
      assert.match(md.content, /Only in this game:\*\* Indie \(Genre\)/);
      assert.match(md.content, /\$5\.00 lower than your game/);
      assert.match(md.content, /12 months earlier than your game/);
      assert.match(md.content, /Aligned from launch month \(M\+0\) through M\+5\./);
      assert.match(md.content, /\| M\+1 \| 0 \| — \|/);
      assert.match(md.content, /\| M\+2 \| 90 \| 0 \|/);

      const csv = buildCombinedReport(
        sampleForecast(),
        sampleProfileRecommendation(),
        "csv",
        exportedAt,
      );
      const rows = parseCsvRows(csv.content);
      const header = rows[0];
      assert.equal(header[0], "section");
      const lifecycleRows = rows.filter((r) => r[1] === "lifecycle_ccu");
      assert.equal(lifecycleRows.length, 12); // 6 offsets * 2 series
      const avgIdx = header.indexOf("avg_ccu");
      const stageIdx = header.indexOf("month_or_stage");
      const idIdx = header.indexOf("app_id");
      const peerM1 = lifecycleRows.find((r) => r[idIdx] === "101" && r[stageIdx] === "M+1");
      const peerM2 = lifecycleRows.find((r) => r[idIdx] === "101" && r[stageIdx] === "M+2");
      assert.equal(peerM1?.[avgIdx], "");
      assert.equal(peerM2?.[avgIdx], "0");

      const json = buildCombinedReport(
        sampleForecast(),
        sampleProfileRecommendation(),
        "json",
        exportedAt,
      );
      const parsed = JSON.parse(json.content);
      assert.equal(parsed.report_type, "combined_analysis_report");
      assert.deepEqual(parsed.sections_available, {
        forecast: true,
        recommendations: true,
      });
      assert.deepEqual(parsed.missing_sections, []);
      assert.equal(parsed.forecast.prediction.predicted_avg_ccu, 172.25);
      assert.equal(parsed.recommendations.kind, "profile");
      assert.equal(parsed.recommendations.lifecycle_ccu_comparison.series[1].values[1], null);
      assert.equal(parsed.recommendations.lifecycle_ccu_comparison.series[1].values[2], 0);
    });

    it("honestly discloses missing sections when only one workflow result exists", () => {
      const forecastOnlyMd = buildCombinedReport(
        sampleForecast(),
        null,
        "md",
        exportedAt,
      );
      assert.match(forecastOnlyMd.content, /Forecast section:\*\* Included/);
      assert.match(forecastOnlyMd.content, /Game comparison section:\*\* Not yet available/);
      assert.match(forecastOnlyMd.content, /Run a comparison on the Game Comparison page/);

      const recOnlyJson = buildCombinedReport(
        null,
        sampleProfileRecommendation(),
        "json",
        exportedAt,
      );
      const parsed = JSON.parse(recOnlyJson.content);
      assert.deepEqual(parsed.missing_sections, ["forecast"]);
      assert.equal(parsed.forecast, null);
      assert.equal(parsed.recommendations.kind, "profile");

      assert.throws(
        () => buildCombinedReport(null, null, "md", exportedAt),
        /No forecast or recommendation result is available/i,
      );
    });
  });
});
