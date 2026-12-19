import {
  isStoredProfileRecommendation,
  type StoredForecastResult,
  type StoredLegacyRecommendationResult,
  type StoredProfileRecommendationResult,
  type StoredRecommendationResult,
} from "../context/workspace-results-context";
import type {
  CcuComparisonSeries,
  GameRecommendationItem,
  GameSummary,
  LifecycleCcuComparison,
  ProfileGameRecommendationItem,
} from "./api";
import {
  describeLaunchDateComparison,
  describePriceComparison,
  formatComparisonPeriodLabel,
  formatPriceUsd,
} from "./recommendations";

export type ReportKind = "forecast" | "recommendations" | "combined";
export type ReportFormat = "md" | "csv" | "json";

export type GeneratedReport = {
  kind: ReportKind;
  format: ReportFormat;
  filename: string;
  mimeType: string;
  content: string;
  generatedAt: string;
};

const MIME_TYPES: Record<ReportFormat, string> = {
  md: "text/markdown;charset=utf-8",
  csv: "text/csv;charset=utf-8",
  json: "application/json;charset=utf-8",
};

const CCU_NUMBER = new Intl.NumberFormat("en", {
  maximumFractionDigits: 2,
});

export function escapeCsvCell(
  value: string | number | boolean | null | undefined,
): string {
  if (value === null || value === undefined) {
    return "";
  }
  const text = String(value);
  if (
    text.includes(",") ||
    text.includes('"') ||
    text.includes("\n") ||
    text.includes("\r")
  ) {
    return `"${text.replaceAll('"', '""')}"`;
  }
  return text;
}

export function buildCsvLine(
  cells: ReadonlyArray<string | number | boolean | null | undefined>,
): string {
  return cells.map(escapeCsvCell).join(",");
}

function escapeMarkdownCell(value: string): string {
  return value.replaceAll("|", "\\|").replaceAll(/\r?\n/g, " ");
}

function slugifyName(name: string, fallback: string): string {
  const slug = name
    .toLowerCase()
    .replaceAll(/[^a-z0-9]+/g, "-")
    .replaceAll(/^-+|-+$/g, "")
    .slice(0, 48);
  return slug || fallback;
}

function dateStamp(isoTimestamp: string): string {
  const parsed = Date.parse(isoTimestamp);
  const date = Number.isFinite(parsed) ? new Date(parsed) : new Date();
  return date.toISOString().slice(0, 10);
}

function formatCcuValue(value: number | null): string {
  if (value === null) {
    return "Missing";
  }
  return CCU_NUMBER.format(value);
}

function formatSimilarityPercent(score: number): string {
  return `${(score * 100).toFixed(1)}%`;
}

function formatListOrNone(items: ReadonlyArray<string>): string {
  return items.length > 0 ? items.join(", ") : "None";
}

function buildForecastMarkdown(
  forecast: StoredForecastResult,
  exportedAt: string,
): string {
  const { request, response, generatedAt } = forecast;
  const lines: string[] = [
    "# Next-Month CCU Forecast Report",
    "",
    `- **Game name:** ${response.game_name}`,
    `- **Input month:** ${response.input_month}`,
    `- **Prediction month:** ${response.prediction_month}`,
    `- **Consecutive history months:** ${response.consecutive_history_months}`,
    `- **Predicted average CCU:** ${CCU_NUMBER.format(response.predicted_avg_ccu)} (exact: ${response.predicted_avg_ccu})`,
    `- **Forecast generated at:** ${generatedAt}`,
    `- **Report generated at:** ${exportedAt}`,
    "",
    "## Submitted Monthly Observations",
    "",
    "| Month | Average CCU |",
    "| --- | ---: |",
  ];

  for (const obs of request.observations) {
    lines.push(
      `| ${escapeMarkdownCell(obs.month)} | ${obs.avg_players} |`,
    );
  }

  lines.push("");
  return lines.join("\n");
}

function buildForecastCsv(
  forecast: StoredForecastResult,
  exportedAt: string,
): string {
  const { request, response, generatedAt } = forecast;
  const header = buildCsvLine([
    "section",
    "game_name",
    "month",
    "avg_ccu",
    "input_month",
    "prediction_month",
    "consecutive_history_months",
    "result_generated_at",
    "report_generated_at",
  ]);

  const rows = request.observations.map((obs) =>
    buildCsvLine([
      "observed_history",
      response.game_name,
      obs.month,
      obs.avg_players,
      response.input_month,
      response.prediction_month,
      response.consecutive_history_months,
      generatedAt,
      exportedAt,
    ]),
  );

  rows.push(
    buildCsvLine([
      "forecast",
      response.game_name,
      response.prediction_month,
      response.predicted_avg_ccu,
      response.input_month,
      response.prediction_month,
      response.consecutive_history_months,
      generatedAt,
      exportedAt,
    ]),
  );

  return [header, ...rows].join("\n") + "\n";
}

function buildForecastJson(
  forecast: StoredForecastResult,
  exportedAt: string,
): string {
  return JSON.stringify(
    {
      report_type: "next_month_forecast",
      report_generated_at: exportedAt,
      result_generated_at: forecast.generatedAt,
      request: forecast.request,
      prediction: forecast.response,
    },
    null,
    2,
  );
}

export function buildForecastReport(
  forecast: StoredForecastResult | null,
  format: ReportFormat,
  exportedAt = new Date().toISOString(),
): GeneratedReport {
  if (!forecast) {
    throw new Error(
      "No forecast result is available. Run a prediction before generating a forecast report.",
    );
  }

  const slug = slugifyName(forecast.response.game_name, "game");
  const filename = `next-month-forecast-${slug}-${dateStamp(exportedAt)}.${format}`;

  const content =
    format === "md"
      ? buildForecastMarkdown(forecast, exportedAt)
      : format === "csv"
        ? buildForecastCsv(forecast, exportedAt)
        : buildForecastJson(forecast, exportedAt);

  return {
    kind: "forecast",
    format,
    filename,
    mimeType: MIME_TYPES[format],
    content,
    generatedAt: exportedAt,
  };
}

function renderGameProfileMarkdown(game: GameSummary): string[] {
  return [
    `- **Game:** ${game.name} (AppID ${game.app_id})`,
    `- **Genres:** ${formatListOrNone(game.genres)}`,
    `- **Categories:** ${formatListOrNone(game.categories)}`,
    `- **Tags:** ${formatListOrNone(game.tags)}`,
    `- **CCU history available:** ${game.has_ccu_history ? "Yes" : "No"}`,
  ];
}

function renderComparisonTableMarkdown(
  months: ReadonlyArray<string>,
  series: ReadonlyArray<CcuComparisonSeries>,
): string[] {
  if (months.length === 0 || series.length === 0) {
    return [
      "No historical monthly average CCU observations are available for comparison.",
    ];
  }

  const headerCells = [
    "Month",
    ...series.map((item) =>
      escapeMarkdownCell(`${item.name} (${item.app_id})`),
    ),
  ];
  const dividerCells = ["---", ...series.map(() => "---:")];

  const lines: string[] = [
    "Missing months are shown as `—` and are never filled with zero; `0` represents observed zero average CCU.",
    "",
    `| ${headerCells.join(" | ")} |`,
    `| ${dividerCells.join(" | ")} |`,
  ];

  for (let monthIndex = 0; monthIndex < months.length; monthIndex += 1) {
    const month = months[monthIndex] ?? "";
    const values = series.map((item) => {
      const value = item.values[monthIndex] ?? null;
      return value === null ? "—" : formatCcuValue(value);
    });
    lines.push(`| ${escapeMarkdownCell(month)} | ${values.join(" | ")} |`);
  }

  return lines;
}

function buildProfileRecommendationsMarkdownBody(
  stored: StoredProfileRecommendationResult,
  headingPrefix = "##",
): string[] {
  const { response, generatedAt } = stored;
  const {
    input_profile,
    comparison_period,
    recommendations,
    lifecycle_ccu_comparison,
    warnings,
  } = response;

  const subHeading = `${headingPrefix}#`;
  const lines: string[] = [
    `- **Results generated at:** ${generatedAt}`,
    `- **Game name:** ${input_profile.game_name ?? "Untitled game"}`,
    `- **Actual launch date:** ${input_profile.launch_date}`,
    `- **Price:** ${formatPriceUsd(input_profile.price)}`,
    `- **Comparison period:** ${formatComparisonPeriodLabel(comparison_period)} (${input_profile.monthly_ccu.length} months submitted)`,
    `- **Genres:** ${formatListOrNone(input_profile.genres)}`,
    `- **Categories:** ${formatListOrNone(input_profile.categories)}`,
    `- **Tags:** ${formatListOrNone(input_profile.tags)}`,
    "",
    `${subHeading} Submitted Client Monthly Average CCU`,
    "",
    "| Offset | Month | Average CCU |",
    "| --- | --- | ---: |",
  ];

  input_profile.monthly_ccu.forEach((point, index) => {
    lines.push(
      `| M+${index} | ${escapeMarkdownCell(point.month)} | ${point.avg_players} |`,
    );
  });

  if (warnings.length > 0) {
    lines.push("", `${subHeading} Data & Matching Notes`, "");
    for (const warning of warnings) {
      lines.push(`- ${warning}`);
    }
  }

  lines.push(
    "",
    `${subHeading} Recommended Similar Games`,
    "",
    "Matches are selected strictly from games with usable historical post-launch CCU data using weighted Jaccard similarity (tags 50%, genres 30%, categories 20%). This eligibility filter may affect similarity scores.",
    "",
  );

  if (recommendations.length === 0) {
    lines.push(
      "No games with usable historical post-launch CCU data matched this profile.",
    );
  } else {
    recommendations.forEach(
      (rec: ProfileGameRecommendationItem, index: number) => {
        const onlyClient = [
          ...rec.missing_from_recommended_genres.map((item) => `${item} (Genre)`),
          ...rec.missing_from_recommended_categories.map(
            (item) => `${item} (Category)`,
          ),
          ...rec.missing_from_recommended_tags.map((item) => `${item} (Tag)`),
        ];
        const onlyPeer = [
          ...rec.extra_in_recommended_genres.map((item) => `${item} (Genre)`),
          ...rec.extra_in_recommended_categories.map(
            (item) => `${item} (Category)`,
          ),
          ...rec.extra_in_recommended_tags.map((item) => `${item} (Tag)`),
        ];
        lines.push(
          `${subHeading}# ${index + 1}. ${escapeMarkdownCell(rec.name)} (AppID ${rec.app_id})`,
          "",
          `- **Similarity score:** ${formatSimilarityPercent(rec.similarity_score)} (exact: ${rec.similarity_score})`,
          `- **Price comparison:** ${formatPriceUsd(rec.price)} — ${describePriceComparison(rec.price_comparison)}`,
          `- **Launch-date comparison:** ${rec.release_date ?? "Unknown"} — ${describeLaunchDateComparison(rec.launch_date_comparison)}`,
          `- **Shared genres:** ${formatListOrNone(rec.shared_genres)}`,
          `- **Shared categories:** ${formatListOrNone(rec.shared_categories)}`,
          `- **Shared tags:** ${formatListOrNone(rec.shared_tags)}`,
          `- **Only in your game:** ${formatListOrNone(onlyClient)}`,
          `- **Only in this game:** ${formatListOrNone(onlyPeer)}`,
          "",
        );
      },
    );
  }

  lines.push(
    `${subHeading} Lifecycle Monthly Average CCU Comparison`,
    "",
    ...renderLifecycleTableMarkdown(lifecycle_ccu_comparison),
  );

  return lines;
}

function renderLifecycleTableMarkdown(
  lifecycle: LifecycleCcuComparison,
): string[] {
  const lines: string[] = [lifecycle.coverage_note, ""];
  if (lifecycle.month_offsets.length === 0 || lifecycle.series.length === 0) {
    lines.push("No post-launch CCU observations are available for comparison.");
    return lines;
  }

  const headerCells = [
    "Stage",
    ...lifecycle.series.map((series) =>
      escapeMarkdownCell(
        series.role === "client" ? `${series.name} (Your game)` : `${series.name} (${series.app_id})`,
      ),
    ),
  ];
  const dividerCells = ["---", ...lifecycle.series.map(() => "---:")];

  lines.push(
    "Missing months are shown as `—` and are never filled with zero; `0` represents observed zero average CCU.",
    "",
    `| ${headerCells.join(" | ")} |`,
    `| ${dividerCells.join(" | ")} |`,
  );

  lifecycle.month_offsets.forEach((offset, offsetIndex) => {
    const values = lifecycle.series.map((series) => {
      const value = series.values[offsetIndex] ?? null;
      return value === null ? "—" : formatCcuValue(value);
    });
    lines.push(`| M+${offset} | ${values.join(" | ")} |`);
  });

  return lines;
}

function buildRecommendationsMarkdown(
  stored: StoredRecommendationResult,
  exportedAt: string,
): string {
  if (isStoredProfileRecommendation(stored)) {
    return [
      "# Similar-Games Recommendation Report",
      "",
      `- **Report generated at:** ${exportedAt}`,
      "",
      "## Client Game Profile",
      "",
      ...buildProfileRecommendationsMarkdownBody(stored, "##"),
      "",
    ].join("\n");
  }

  const { response, generatedAt } = stored;
  const { selected_game, recommendations, ccu_comparison, warnings } = response;

  const lines: string[] = [
    "# Similar-Games Recommendation Report",
    "",
    `- **Results generated at:** ${generatedAt}`,
    `- **Report generated at:** ${exportedAt}`,
    "",
    "## Selected Game",
    "",
    ...renderGameProfileMarkdown(selected_game),
    `- **Observed CCU months:** ${response.selected_ccu_history.length}`,
  ];

  if (warnings.length > 0) {
    lines.push("", "## Data & Matching Warnings", "");
    for (const warning of warnings) {
      lines.push(`- ${warning}`);
    }
  }

  lines.push("", "## Recommended Similar Games", "");
  if (recommendations.length === 0) {
    lines.push("No similar games were returned for this title.");
  } else {
    lines.push(
      "| Rank | Game | AppID | Similarity | Shared Genres | Shared Categories | Shared Tags | CCU History | Explanation |",
      "| ---: | --- | ---: | ---: | --- | --- | --- | --- | --- |",
    );
    recommendations.forEach((rec: GameRecommendationItem, idx: number) => {
      lines.push(
        `| ${idx + 1} | ${escapeMarkdownCell(rec.name)} | ${rec.app_id} | ${formatSimilarityPercent(rec.similarity_score)} | ${escapeMarkdownCell(formatListOrNone(rec.shared_genres))} | ${escapeMarkdownCell(formatListOrNone(rec.shared_categories))} | ${escapeMarkdownCell(formatListOrNone(rec.shared_tags))} | ${rec.has_ccu_history ? `${rec.ccu_history.length} months` : "No CCU history"} | ${escapeMarkdownCell(rec.explanation || "None")} |`,
      );
    });
  }

  lines.push(
    "",
    "## Historical Monthly Average CCU Comparison",
    "",
    ...renderComparisonTableMarkdown(
      ccu_comparison.months,
      ccu_comparison.series,
    ),
    "",
  );

  return lines.join("\n");
}

function buildRecommendationsCsv(
  stored: StoredRecommendationResult,
  exportedAt: string,
): string {
  if (isStoredProfileRecommendation(stored)) {
    const header = buildCsvLine([
      "record_type",
      "app_id",
      "game_name",
      "role",
      "similarity_score",
      "launch_date",
      "price_usd",
      "comparison_period",
      "genres",
      "categories",
      "tags",
      "shared_genres",
      "shared_categories",
      "shared_tags",
      "only_in_your_game",
      "only_in_this_game",
      "price_comparison",
      "launch_date_comparison",
      "month_or_stage",
      "avg_ccu",
      "note",
      "result_generated_at",
      "report_generated_at",
    ]);
    return [header, ...buildProfileRecommendationCsvRows(stored, exportedAt)].join("\n") + "\n";
  }

  const { response, generatedAt } = stored as StoredLegacyRecommendationResult;
  const { selected_game, recommendations, ccu_comparison, warnings } = response;

  const header = buildCsvLine([
    "record_type",
    "app_id",
    "game_name",
    "role",
    "similarity_score",
    "genres",
    "categories",
    "tags",
    "shared_genres",
    "shared_categories",
    "shared_tags",
    "explanation",
    "has_ccu_history",
    "observed_months",
    "month",
    "avg_ccu",
    "warning",
    "result_generated_at",
    "report_generated_at",
  ]);

  const rows: string[] = [];

  rows.push(
    buildCsvLine([
      "selected_game",
      selected_game.app_id,
      selected_game.name,
      "selected",
      null,
      selected_game.genres.join("; "),
      selected_game.categories.join("; "),
      selected_game.tags.join("; "),
      "",
      "",
      "",
      "",
      selected_game.has_ccu_history,
      response.selected_ccu_history.length,
      "",
      null,
      "",
      generatedAt,
      exportedAt,
    ]),
  );

  for (const rec of recommendations) {
    rows.push(
      buildCsvLine([
        "recommendation",
        rec.app_id,
        rec.name,
        "recommended",
        rec.similarity_score,
        rec.genres.join("; "),
        rec.categories.join("; "),
        rec.tags.join("; "),
        rec.shared_genres.join("; "),
        rec.shared_categories.join("; "),
        rec.shared_tags.join("; "),
        rec.explanation,
        rec.has_ccu_history,
        rec.ccu_history.length,
        "",
        null,
        "",
        generatedAt,
        exportedAt,
      ]),
    );
  }

  for (const warning of warnings) {
    rows.push(
      buildCsvLine([
        "warning",
        selected_game.app_id,
        selected_game.name,
        "selected",
        null,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        null,
        null,
        "",
        null,
        warning,
        generatedAt,
        exportedAt,
      ]),
    );
  }

  for (
    let monthIndex = 0;
    monthIndex < ccu_comparison.months.length;
    monthIndex += 1
  ) {
    const month = ccu_comparison.months[monthIndex] ?? "";
    for (const series of ccu_comparison.series) {
      const value = series.values[monthIndex] ?? null;
      rows.push(
        buildCsvLine([
          "ccu_comparison",
          series.app_id,
          series.name,
          series.role,
          null,
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          series.has_ccu_history,
          series.observed_months,
          month,
          value,
          "",
          generatedAt,
          exportedAt,
        ]),
      );
    }
  }

  return [header, ...rows].join("\n") + "\n";
}

function buildProfileRecommendationCsvRows(
  stored: StoredProfileRecommendationResult,
  exportedAt: string,
): string[] {
  const { response, generatedAt } = stored;
  const {
    input_profile,
    comparison_period,
    recommendations,
    lifecycle_ccu_comparison,
    warnings,
  } = response;
  const rows: string[] = [];

  rows.push(
    buildCsvLine([
      "client_profile",
      -1,
      input_profile.game_name ?? "Untitled game",
      "client",
      null,
      input_profile.launch_date,
      input_profile.price,
      comparison_period,
      input_profile.genres.join("; "),
      input_profile.categories.join("; "),
      input_profile.tags.join("; "),
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      null,
      "",
      generatedAt,
      exportedAt,
    ]),
  );

  input_profile.monthly_ccu.forEach((point, index) => {
    rows.push(
      buildCsvLine([
        "client_monthly_ccu",
        -1,
        input_profile.game_name ?? "Untitled game",
        "client",
        null,
        input_profile.launch_date,
        input_profile.price,
        comparison_period,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        `M+${index} (${point.month})`,
        point.avg_players,
        "",
        generatedAt,
        exportedAt,
      ]),
    );
  });

  for (const rec of recommendations) {
    const onlyClient = [
      ...rec.missing_from_recommended_genres.map((item) => `${item} (Genre)`),
      ...rec.missing_from_recommended_categories.map(
        (item) => `${item} (Category)`,
      ),
      ...rec.missing_from_recommended_tags.map((item) => `${item} (Tag)`),
    ];
    const onlyPeer = [
      ...rec.extra_in_recommended_genres.map((item) => `${item} (Genre)`),
      ...rec.extra_in_recommended_categories.map(
        (item) => `${item} (Category)`,
      ),
      ...rec.extra_in_recommended_tags.map((item) => `${item} (Tag)`),
    ];
    rows.push(
      buildCsvLine([
        "recommendation",
        rec.app_id,
        rec.name,
        "recommended",
        rec.similarity_score,
        rec.release_date ?? "",
        rec.price,
        comparison_period,
        rec.genres.join("; "),
        rec.categories.join("; "),
        rec.tags.join("; "),
        rec.shared_genres.join("; "),
        rec.shared_categories.join("; "),
        rec.shared_tags.join("; "),
        onlyClient.join("; "),
        onlyPeer.join("; "),
        describePriceComparison(rec.price_comparison),
        describeLaunchDateComparison(rec.launch_date_comparison),
        "",
        null,
        rec.explanation,
        generatedAt,
        exportedAt,
      ]),
    );
  }

  for (const warning of warnings) {
    rows.push(
      buildCsvLine([
        "warning",
        null,
        "",
        "",
        null,
        "",
        null,
        comparison_period,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        null,
        warning,
        generatedAt,
        exportedAt,
      ]),
    );
  }

  rows.push(
    buildCsvLine([
      "lifecycle_meta",
      null,
      "",
      "",
      null,
      "",
      null,
      lifecycle_ccu_comparison.period,
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      null,
      lifecycle_ccu_comparison.coverage_note,
      generatedAt,
      exportedAt,
    ]),
  );

  lifecycle_ccu_comparison.month_offsets.forEach((offset, offsetIndex) => {
    for (const series of lifecycle_ccu_comparison.series) {
      const value = series.values[offsetIndex] ?? null;
      rows.push(
        buildCsvLine([
          "lifecycle_ccu",
          series.app_id,
          series.name,
          series.role,
          null,
          series.release_date ?? "",
          null,
          lifecycle_ccu_comparison.period,
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          `M+${offset}`,
          value,
          "",
          generatedAt,
          exportedAt,
        ]),
      );
    }
  });

  return rows;
}

function buildRecommendationsJson(
  stored: StoredRecommendationResult,
  exportedAt: string,
): string {
  if (isStoredProfileRecommendation(stored)) {
    const { response, generatedAt } = stored;
    return JSON.stringify(
      {
        report_type: "profile_similar_games_recommendations",
        report_generated_at: exportedAt,
        result_generated_at: generatedAt,
        input_profile: response.input_profile,
        comparison_period: response.comparison_period,
        recommendations: response.recommendations,
        lifecycle_ccu_comparison: response.lifecycle_ccu_comparison,
        ccu_comparison: response.ccu_comparison,
        warnings: response.warnings,
      },
      null,
      2,
    );
  }

  const { response, generatedAt } = stored;
  return JSON.stringify(
    {
      report_type: "similar_games_recommendations",
      report_generated_at: exportedAt,
      result_generated_at: generatedAt,
      selected_game: response.selected_game,
      recommendations: response.recommendations,
      selected_ccu_history: response.selected_ccu_history,
      ccu_comparison: response.ccu_comparison,
      warnings: response.warnings,
    },
    null,
    2,
  );
}

export function buildRecommendationsReport(
  recommendation: StoredRecommendationResult | null,
  format: ReportFormat,
  exportedAt = new Date().toISOString(),
): GeneratedReport {
  if (!recommendation) {
    throw new Error(
      "No recommendation result is available. Run a recommendation comparison before generating a recommendations report.",
    );
  }

  const gameLabel = isStoredProfileRecommendation(recommendation)
    ? (recommendation.response.input_profile.game_name ?? "game-profile")
    : recommendation.response.selected_game.name;
  const slug = slugifyName(gameLabel, "game");
  const filename = `similar-games-${slug}-${dateStamp(exportedAt)}.${format}`;

  const content =
    format === "md"
      ? buildRecommendationsMarkdown(recommendation, exportedAt)
      : format === "csv"
        ? buildRecommendationsCsv(recommendation, exportedAt)
        : buildRecommendationsJson(recommendation, exportedAt);

  return {
    kind: "recommendations",
    format,
    filename,
    mimeType: MIME_TYPES[format],
    content,
    generatedAt: exportedAt,
  };
}

function buildCombinedMarkdown(
  forecast: StoredForecastResult | null,
  recommendation: StoredRecommendationResult | null,
  exportedAt: string,
): string {
  const missing: string[] = [];
  if (!forecast) {
    missing.push("Next-Month CCU Forecast");
  }
  if (!recommendation) {
    missing.push("Game Comparison Analysis");
  }

  const lines: string[] = [
    "# Steam Game Launch Advisor — Combined Analysis Report",
    "",
    `- **Report generated at:** ${exportedAt}`,
    `- **Forecast section:** ${forecast ? "Included" : "Not yet available"}`,
    `- **Game comparison section:** ${recommendation ? "Included" : "Not yet available"}`,
  ];

  if (missing.length > 0) {
    lines.push(
      `- **Missing sections:** ${missing.join("; ")} (no values were invented for unavailable sections).`,
    );
  }

  lines.push("", "## 1. Next-Month CCU Forecast", "");
  if (!forecast) {
    lines.push(
      "Not yet available. Run a next-month CCU forecast on the Predict page to include this section in the combined report.",
      "",
    );
  } else {
    lines.push(
      `- **Game name:** ${forecast.response.game_name}`,
      `- **Input month:** ${forecast.response.input_month}`,
      `- **Prediction month:** ${forecast.response.prediction_month}`,
      `- **Consecutive history months:** ${forecast.response.consecutive_history_months}`,
      `- **Predicted average CCU:** ${CCU_NUMBER.format(forecast.response.predicted_avg_ccu)} (exact: ${forecast.response.predicted_avg_ccu})`,
      `- **Forecast generated at:** ${forecast.generatedAt}`,
      "",
      "### Submitted Monthly Observations",
      "",
      "| Month | Average CCU |",
      "| --- | ---: |",
    );
    for (const obs of forecast.request.observations) {
      lines.push(`| ${escapeMarkdownCell(obs.month)} | ${obs.avg_players} |`);
    }
    lines.push("");
  }

  lines.push(
    "## 2. Game Comparison Analysis",
    "",
  );
  if (!recommendation) {
    lines.push(
      "Not yet available. Run a comparison on the Game Comparison page to include this section in the combined report.",
      "",
    );
  } else if (isStoredProfileRecommendation(recommendation)) {
    lines.push(...buildProfileRecommendationsMarkdownBody(recommendation, "##"));
    lines.push("");
  } else {
    lines.push(
      `- **Results generated at:** ${recommendation.generatedAt}`,
      "",
      ...renderGameProfileMarkdown(recommendation.response.selected_game),
      `- **Observed CCU months:** ${recommendation.response.selected_ccu_history.length}`,
    );
    if (recommendation.response.warnings.length > 0) {
      lines.push("", "### Data & Matching Warnings", "");
      for (const warning of recommendation.response.warnings) {
        lines.push(`- ${warning}`);
      }
    }
    lines.push("", "### Recommended Similar Games", "");
    recommendation.response.recommendations.forEach((rec, index) => {
      lines.push(
        `- **#${index + 1} ${rec.name} (AppID ${rec.app_id})** — ${formatSimilarityPercent(rec.similarity_score)} similarity; shared genres: ${formatListOrNone(rec.shared_genres)}; shared categories: ${formatListOrNone(rec.shared_categories)}; shared tags: ${formatListOrNone(rec.shared_tags)}`,
      );
    });
    lines.push(
      "",
      "### Historical Monthly Average CCU Comparison",
      "",
      ...renderComparisonTableMarkdown(
        recommendation.response.ccu_comparison.months,
        recommendation.response.ccu_comparison.series,
      ),
      "",
    );
  }

  return lines.join("\n");
}

function buildCombinedCsv(
  forecast: StoredForecastResult | null,
  recommendation: StoredRecommendationResult | null,
  exportedAt: string,
): string {
  const header = buildCsvLine([
    "section",
    "record_type",
    "app_id",
    "game_name",
    "role",
    "similarity_score",
    "launch_date",
    "price_usd",
    "comparison_period",
    "genres",
    "categories",
    "tags",
    "shared_genres",
    "shared_categories",
    "shared_tags",
    "only_in_your_game",
    "only_in_this_game",
    "price_comparison",
    "launch_date_comparison",
    "month_or_stage",
    "avg_ccu",
    "note",
    "result_generated_at",
    "report_generated_at",
  ]);
  const rows: string[] = [header];

  if (!forecast) {
    rows.push(
      buildCsvLine([
        "forecast",
        "missing_section",
        null,
        "",
        "",
        null,
        "",
        null,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        null,
        "Next-month CCU forecast is not yet available.",
        "",
        exportedAt,
      ]),
    );
  } else {
    for (const obs of forecast.request.observations) {
      rows.push(
        buildCsvLine([
          "forecast",
          "observed_history",
          null,
          forecast.response.game_name,
          "client",
          null,
          "",
          null,
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          obs.month,
          obs.avg_players,
          `Input month: ${forecast.response.input_month}`,
          forecast.generatedAt,
          exportedAt,
        ]),
      );
    }
    rows.push(
      buildCsvLine([
        "forecast",
        "prediction",
        null,
        forecast.response.game_name,
        "forecast",
        null,
        "",
        null,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        forecast.response.prediction_month,
        forecast.response.predicted_avg_ccu,
        `Consecutive history months: ${forecast.response.consecutive_history_months}`,
        forecast.generatedAt,
        exportedAt,
      ]),
    );
  }

  if (!recommendation) {
    rows.push(
      buildCsvLine([
        "recommendations",
        "missing_section",
        null,
        "",
        "",
        null,
        "",
        null,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        null,
        "Game comparison analysis is not yet available.",
        "",
        exportedAt,
      ]),
    );
  } else if (isStoredProfileRecommendation(recommendation)) {
    for (const line of buildProfileRecommendationCsvRows(
      recommendation,
      exportedAt,
    )) {
      rows.push(`recommendations,${line}`);
    }
  } else {
    const { response, generatedAt } = recommendation;
    rows.push(
      buildCsvLine([
        "recommendations",
        "selected_game",
        response.selected_game.app_id,
        response.selected_game.name,
        "selected",
        null,
        "",
        null,
        "",
        response.selected_game.genres.join("; "),
        response.selected_game.categories.join("; "),
        response.selected_game.tags.join("; "),
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        null,
        "",
        generatedAt,
        exportedAt,
      ]),
    );
    for (const rec of response.recommendations) {
      rows.push(
        buildCsvLine([
          "recommendations",
          "recommendation",
          rec.app_id,
          rec.name,
          "recommended",
          rec.similarity_score,
          "",
          null,
          "",
          rec.genres.join("; "),
          rec.categories.join("; "),
          rec.tags.join("; "),
          rec.shared_genres.join("; "),
          rec.shared_categories.join("; "),
          rec.shared_tags.join("; "),
          "",
          "",
          "",
          "",
          "",
          null,
          rec.explanation,
          generatedAt,
          exportedAt,
        ]),
      );
    }
    response.ccu_comparison.months.forEach((month, monthIndex) => {
      for (const series of response.ccu_comparison.series) {
        rows.push(
          buildCsvLine([
            "recommendations",
            "ccu_comparison",
            series.app_id,
            series.name,
            series.role,
            null,
            "",
            null,
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            month,
            series.values[monthIndex] ?? null,
            "",
            generatedAt,
            exportedAt,
          ]),
        );
      }
    });
  }

  return rows.join("\n") + "\n";
}

function buildCombinedJson(
  forecast: StoredForecastResult | null,
  recommendation: StoredRecommendationResult | null,
  exportedAt: string,
): string {
  const missingSections: string[] = [];
  if (!forecast) {
    missingSections.push("forecast");
  }
  if (!recommendation) {
    missingSections.push("recommendations");
  }

  return JSON.stringify(
    {
      report_type: "combined_analysis_report",
      report_generated_at: exportedAt,
      sections_available: {
        forecast: forecast !== null,
        recommendations: recommendation !== null,
      },
      missing_sections: missingSections,
      forecast: forecast
        ? {
            result_generated_at: forecast.generatedAt,
            request: forecast.request,
            prediction: forecast.response,
          }
        : null,
      recommendations: recommendation
        ? isStoredProfileRecommendation(recommendation)
          ? {
              kind: "profile",
              result_generated_at: recommendation.generatedAt,
              input_profile: recommendation.response.input_profile,
              comparison_period: recommendation.response.comparison_period,
              recommendations: recommendation.response.recommendations,
              lifecycle_ccu_comparison:
                recommendation.response.lifecycle_ccu_comparison,
              ccu_comparison: recommendation.response.ccu_comparison,
              warnings: recommendation.response.warnings,
            }
          : {
              kind: "legacy",
              result_generated_at: recommendation.generatedAt,
              selected_game: recommendation.response.selected_game,
              recommendations: recommendation.response.recommendations,
              selected_ccu_history:
                recommendation.response.selected_ccu_history,
              ccu_comparison: recommendation.response.ccu_comparison,
              warnings: recommendation.response.warnings,
            }
        : null,
    },
    null,
    2,
  );
}

export function buildCombinedReport(
  forecast: StoredForecastResult | null,
  recommendation: StoredRecommendationResult | null,
  format: ReportFormat,
  exportedAt = new Date().toISOString(),
): GeneratedReport {
  if (!forecast && !recommendation) {
    throw new Error(
      "No forecast or recommendation result is available yet. Complete at least one workflow before generating the combined report.",
    );
  }

  const label = forecast
    ? forecast.response.game_name
    : recommendation
      ? isStoredProfileRecommendation(recommendation)
        ? (recommendation.response.input_profile.game_name ?? "game-profile")
        : recommendation.response.selected_game.name
      : "workspace";
  const slug = slugifyName(label, "workspace");
  const filename = `steam-launch-advisor-report-${slug}-${dateStamp(exportedAt)}.${format}`;

  const content =
    format === "md"
      ? buildCombinedMarkdown(forecast, recommendation, exportedAt)
      : format === "csv"
        ? buildCombinedCsv(forecast, recommendation, exportedAt)
        : buildCombinedJson(forecast, recommendation, exportedAt);

  return {
    kind: "combined",
    format,
    filename,
    mimeType: MIME_TYPES[format],
    content,
    generatedAt: exportedAt,
  };
}

export function downloadGeneratedReport(report: GeneratedReport): void {
  const blob = new Blob([report.content], { type: report.mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = report.filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
