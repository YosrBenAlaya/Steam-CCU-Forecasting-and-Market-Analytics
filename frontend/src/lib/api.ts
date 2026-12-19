export const API = {
  health: "http://localhost:8000/api/health",
  overview: "http://localhost:8000/api/overview",
  analysis: "http://localhost:8000/api/analysis",
  predict: "http://localhost:8000/api/predict",
  gameSearch: "http://localhost:8000/api/games/search",
  gameMetadataOptions: "http://localhost:8000/api/games/metadata-options",
  gameRecommendations: (appId: number) =>
    `http://localhost:8000/api/games/${appId}/recommendations`,
  profileRecommendations: "http://localhost:8000/api/recommendations/profile",
} as const;

export type MonthlyObservation = {
  month: string;
  avg_players: number;
};

export type PredictionRequestBody = {
  game_name: string;
  observations: MonthlyObservation[];
};

export type PredictionResponse = {
  game_name: string;
  input_month: string;
  prediction_month: string;
  predicted_avg_ccu: number;
  consecutive_history_months: number;
};

export type HealthResponse = {
  status: string;
};

export type DatasetStatistics = {
  consecutive_monthly_pairs: number | null;
  distinct_games_with_pairs: number | null;
  input_month_min: string | null;
  input_month_max: string | null;
  target_month_min: string | null;
  target_month_max: string | null;
  raw_monthly_observations: number | null;
  raw_monthly_distinct_games: number | null;
  dataset1_unique_games: number | null;
  monthly_games_matching_dataset1: number | null;
  monthly_games_without_dataset1_match: number | null;
  genuine_zero_target_rows: number | null;
};

export type CcuDistribution = {
  count: number | null;
  zero_count: number | null;
  zero_percent: number | null;
  mean: number | null;
  median: number | null;
  percentile_25: number | null;
  percentile_75: number | null;
  iqr: number | null;
  percentile_95: number | null;
  percentile_99: number | null;
  maximum: number | null;
  raw_skewness: number | null;
  log1p_skewness: number | null;
};

export type MonthlyActivityPoint = {
  month: string;
  observed_games: number;
  pair_count: number;
  mean_target_ccu: number;
  median_target_ccu: number;
};

export type ChronologicalSplit = {
  split: string;
  target_month_start: string | null;
  target_month_end: string | null;
  row_count: number;
  game_count: number;
};

export type ProductionModelMetadata = {
  model_name: string;
  feature_configuration: string;
  feature_count: number;
  feature_columns: string[];
  target_transformation: string;
  minimum_history_months: number;
  training_row_count: number;
};

export type OverviewResponse = {
  dataset_statistics: DatasetStatistics | null;
  ccu_distribution: CcuDistribution | null;
  monthly_activity: MonthlyActivityPoint[];
  chronological_splits: ChronologicalSplit[];
  production_model: ProductionModelMetadata | null;
  warnings: string[];
};

export type TrainingEligibility = {
  raw_monthly_observations: number | null;
  valid_average_observations: number | null;
  games_with_valid_observations: number | null;
  inputs_meeting_min_history: number | null;
  inputs_below_min_history: number | null;
  eligible_training_examples: number | null;
  unique_training_games: number | null;
  genuine_zero_targets: number | null;
  metadata_matched_games: number | null;
  games_without_metadata_match: number | null;
  internal_missing_next_month_gaps: number | null;
  terminal_observations_without_next_month: number | null;
  duplicate_appid_month_groups: number | null;
  invalid_monthly_appid_rows: number | null;
  invalid_month_rows: number | null;
};

export type CcuGroupSummary = {
  group: string;
  boundary: string;
  row_count: number;
  input_ccu_min: number;
  input_ccu_max: number;
  target_mean: number;
  target_median: number;
  target_p25: number;
  target_p75: number;
  analysis_split: string;
};

export type MissingnessItem = {
  feature: string;
  missing_count: number;
  missing_percent: number;
  dtype: string;
};

export type RowRetentionScenario = {
  scenario: string;
  rows_available: number;
  percent_of_dataset: number;
  rows_not_available: number;
};

export type CalendarSeasonalityPoint = {
  month_number: number;
  month_label: string;
  years_observed: number;
  avg_observed_games: number;
  mean_of_monthly_means: number;
  mean_of_monthly_medians: number;
};

export type FeatureCorrelationItem = {
  feature: string;
  pair_count: number;
  pearson_with_target: number;
  spearman_with_target: number;
  analysis_split: string;
};

export type ExperimentalEvaluationRow = {
  experiment_source: string;
  model_name: string;
  feature_configuration: string;
  target_transformation: string;
  split: string;
  cohort: string;
  row_count: number | null;
  mae: number;
  rmse: number;
  r2: number;
  median_absolute_error: number;
};

export type FeatureImportanceItem = {
  feature: string;
  importance: number;
  model_name: string;
  feature_configuration: string;
  target_transformation: string;
  experiment_source: string;
};

export type CcuGroupErrorRow = {
  experiment_source: string;
  model_name: string;
  feature_configuration: string;
  target_transformation: string;
  split: string;
  cohort: string;
  ccu_group: string;
  boundary: string;
  row_count: number;
  mae: number;
  rmse: number;
  r2: number;
  median_absolute_error: number;
};

export type MonthlyActualVsPredictedPoint = {
  month: string;
  observation_count: number;
  mean_actual_ccu: number;
  mean_predicted_ccu: number;
  median_actual_ccu: number;
  median_predicted_ccu: number;
  mae: number;
  median_absolute_error: number;
};

export type CcuBandActualVsPredicted = {
  band: string;
  observation_count: number;
  mean_actual_ccu: number;
  mean_predicted_ccu: number;
  median_actual_ccu: number;
  median_predicted_ccu: number;
  mae: number;
  median_absolute_error: number;
};

export type ResidualBucket = {
  bucket: string;
  observation_count: number;
  share_percent: number;
};

export type PredictionComparisonSummary = {
  experiment_source: string;
  model_name: string;
  target_transformation: string;
  split: string;
  cohort: string;
  total_observations: number;
  mean_residual: number;
  median_residual: number;
  p10_residual: number;
  p25_residual: number;
  p75_residual: number;
  p90_residual: number;
  mae: number;
  median_absolute_error: number;
  monthly_series: MonthlyActualVsPredictedPoint[];
  ccu_bands: CcuBandActualVsPredicted[];
  residual_buckets: ResidualBucket[];
};

export type AnalysisResponse = {
  dataset_statistics: DatasetStatistics | null;
  training_eligibility: TrainingEligibility | null;
  ccu_distribution: CcuDistribution | null;
  ccu_groups: CcuGroupSummary[];
  missingness: MissingnessItem[];
  row_retention: RowRetentionScenario[];
  monthly_activity: MonthlyActivityPoint[];
  calendar_seasonality: CalendarSeasonalityPoint[];
  feature_correlations: FeatureCorrelationItem[];
  chronological_splits: ChronologicalSplit[];
  production_model: ProductionModelMetadata | null;
  experimental_evaluations: ExperimentalEvaluationRow[];
  feature_importance: FeatureImportanceItem[];
  ccu_group_errors: CcuGroupErrorRow[];
  prediction_comparison: PredictionComparisonSummary | null;
  warnings: string[];
};

export type GameSummary = {
  app_id: number;
  name: string;
  genres: string[];
  categories: string[];
  tags: string[];
  has_ccu_history: boolean;
};

export type GameSearchStatus = "matched" | "ambiguous" | "not_found";

export type GameSearchResponse = {
  status: GameSearchStatus;
  query: string;
  message: string;
  game: GameSummary | null;
  candidates: GameSummary[];
};

export type MonthlyCcuPoint = {
  month: string;
  avg_players: number;
};

export type GameRecommendationItem = {
  app_id: number;
  name: string;
  genres: string[];
  categories: string[];
  tags: string[];
  has_ccu_history: boolean;
  similarity_score: number;
  shared_genres: string[];
  shared_categories: string[];
  shared_tags: string[];
  explanation: string;
  ccu_history: MonthlyCcuPoint[];
};

export type CcuComparisonSeries = {
  app_id: number;
  name: string;
  role: "selected" | "recommended";
  has_ccu_history: boolean;
  observed_months: number;
  values: Array<number | null>;
};

export type CcuComparison = {
  months: string[];
  series: CcuComparisonSeries[];
};

export type GameRecommendationsResponse = {
  selected_game: GameSummary;
  recommendations: GameRecommendationItem[];
  selected_ccu_history: MonthlyCcuPoint[];
  ccu_comparison: CcuComparison;
  warnings: string[];
};

export type ComparisonPeriod = "6m" | "12m" | "24m" | "36m" | "all";

export type MetadataOptionsResponse = {
  genres: string[];
  categories: string[];
  tags: string[];
};

export type GameProfileRequest = {
  game_name?: string | null;
  launch_date: string;
  price: number;
  genres: string[];
  categories: string[];
  tags: string[];
  monthly_ccu: MonthlyObservation[];
  comparison_period: ComparisonPeriod;
};

export type GameProfileSummary = {
  game_name: string | null;
  launch_date: string;
  price: number;
  genres: string[];
  categories: string[];
  tags: string[];
  monthly_ccu: MonthlyCcuPoint[];
};

export type PriceComparison = {
  input_price: number;
  recommended_price: number | null;
  difference: number | null;
  direction: "lower" | "higher" | "same" | "unknown";
};

export type LaunchDateComparison = {
  input_launch_date: string;
  recommended_launch_date: string | null;
  difference_months: number | null;
  difference_days: number | null;
  relation: "earlier" | "later" | "same" | "unknown";
};

export type ProfileGameRecommendationItem = {
  app_id: number;
  name: string;
  release_date: string | null;
  price: number | null;
  genres: string[];
  categories: string[];
  tags: string[];
  has_ccu_history: boolean;
  similarity_score: number;
  shared_genres: string[];
  shared_categories: string[];
  shared_tags: string[];
  missing_from_recommended_genres: string[];
  missing_from_recommended_categories: string[];
  missing_from_recommended_tags: string[];
  extra_in_recommended_genres: string[];
  extra_in_recommended_categories: string[];
  extra_in_recommended_tags: string[];
  price_comparison: PriceComparison;
  launch_date_comparison: LaunchDateComparison;
  explanation: string;
  ccu_history: MonthlyCcuPoint[];
};

export type LifecycleCcuSeries = {
  app_id: number;
  name: string;
  role: "client" | "recommended";
  release_date: string | null;
  has_ccu_history: boolean;
  has_release_date: boolean;
  observed_months: number;
  skipped_pre_launch_months: number;
  values: Array<number | null>;
};

export type LifecycleCcuComparison = {
  period: ComparisonPeriod;
  month_offsets: number[];
  client_month_count: number;
  all_recommended_common_max_offset: number | null;
  coverage_note: string;
  series: LifecycleCcuSeries[];
};

export type ProfileRecommendationsResponse = {
  input_profile: GameProfileSummary;
  comparison_period: ComparisonPeriod;
  recommendations: ProfileGameRecommendationItem[];
  ccu_comparison: CcuComparison;
  lifecycle_ccu_comparison: LifecycleCcuComparison;
  warnings: string[];
};

export type ApiErrorKind =
  | "network"
  | "validation"
  | "unavailable"
  | "http"
  | "invalid_response";

export class ApiError extends Error {
  readonly status: number | null;
  readonly kind: ApiErrorKind;

  constructor(message: string, kind: ApiErrorKind, status: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function extractFastApiDetail(payload: unknown): string | null {
  if (!isRecord(payload) || !("detail" in payload)) {
    return null;
  }

  const { detail } = payload;
  if (typeof detail === "string" && detail.trim()) {
    return detail.trim();
  }

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        if (typeof item === "string" && item.trim()) {
          return item.trim();
        }
        if (isRecord(item) && typeof item.msg === "string" && item.msg.trim()) {
          const loc = Array.isArray(item.loc)
            ? item.loc
                .filter(
                  (part): part is string | number =>
                    typeof part === "string" || typeof part === "number",
                )
                .join(".")
            : "";
          return loc ? `${loc}: ${item.msg.trim()}` : item.msg.trim();
        }
        return null;
      })
      .filter((message): message is string => message !== null);

    if (messages.length > 0) {
      return messages.join(" ");
    }
  }

  return null;
}

const DEFAULT_TIMEOUT_MS = 10_000;
const CATALOG_TIMEOUT_MS = 25_000;
const NETWORK_ERROR_MESSAGE =
  "Unable to connect to the prediction service. Please check whether the server is running and try again.";

async function parseJsonSafe(
  response: Response,
  throwOnInvalidJson: boolean,
): Promise<unknown> {
  const text = await response.text();
  if (!text.trim()) {
    return null;
  }
  try {
    return JSON.parse(text) as unknown;
  } catch {
    if (throwOnInvalidJson) {
      throw new ApiError(
        `Received a non-JSON response from the API (HTTP ${response.status}).`,
        "invalid_response",
        response.status,
      );
    }
    return null;
  }
}

function classifyHttpError(status: number, detail: string | null): ApiError {
  if (status === 422) {
    return new ApiError(
      detail ?? "The API rejected the prediction request (HTTP 422).",
      "validation",
      status,
    );
  }
  if (status === 503) {
    return new ApiError(
      detail ?? "The prediction model is currently unavailable (HTTP 503).",
      "unavailable",
      status,
    );
  }
  return new ApiError(
    detail ?? `The API returned an unexpected error (HTTP ${status}).`,
    "http",
    status,
  );
}

async function requestJson(
  url: string,
  init: RequestInit,
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<unknown> {
  const callerSignal = init.signal;
  if (callerSignal?.aborted) {
    throw new DOMException("Aborted", "AbortError");
  }

  const controller = new AbortController();
  let timedOut = false;

  const onCallerAbort = () => {
    controller.abort();
  };
  callerSignal?.addEventListener("abort", onCallerAbort, { once: true });

  const timeoutId = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      signal: controller.signal,
    });
  } catch (error) {
    if (timedOut) {
      throw new ApiError(NETWORK_ERROR_MESSAGE, "network", null);
    }
    if (
      callerSignal?.aborted ||
      (error instanceof DOMException && error.name === "AbortError")
    ) {
      throw error;
    }
    throw new ApiError(NETWORK_ERROR_MESSAGE, "network", null);
  } finally {
    globalThis.clearTimeout(timeoutId);
    callerSignal?.removeEventListener("abort", onCallerAbort);
  }

  const payload = await parseJsonSafe(response, response.ok);
  if (!response.ok) {
    throw classifyHttpError(response.status, extractFastApiDetail(payload));
  }

  return payload;
}

function isHealthResponse(value: unknown): value is HealthResponse {
  return (
    isRecord(value) &&
    typeof value.status === "string" &&
    value.status.trim().length > 0
  );
}

function isPredictionResponse(value: unknown): value is PredictionResponse {
  return (
    isRecord(value) &&
    typeof value.game_name === "string" &&
    typeof value.input_month === "string" &&
    typeof value.prediction_month === "string" &&
    typeof value.predicted_avg_ccu === "number" &&
    Number.isFinite(value.predicted_avg_ccu) &&
    typeof value.consecutive_history_months === "number" &&
    Number.isInteger(value.consecutive_history_months)
  );
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isGameSummary(value: unknown): value is GameSummary {
  return (
    isRecord(value) &&
    typeof value.app_id === "number" &&
    Number.isInteger(value.app_id) &&
    typeof value.name === "string" &&
    isStringArray(value.genres) &&
    isStringArray(value.categories) &&
    isStringArray(value.tags) &&
    typeof value.has_ccu_history === "boolean"
  );
}

function isMonthlyCcuPoint(value: unknown): value is MonthlyCcuPoint {
  return (
    isRecord(value) &&
    typeof value.month === "string" &&
    typeof value.avg_players === "number" &&
    Number.isFinite(value.avg_players)
  );
}

function isGameSearchResponse(value: unknown): value is GameSearchResponse {
  return (
    isRecord(value) &&
    (value.status === "matched" ||
      value.status === "ambiguous" ||
      value.status === "not_found") &&
    typeof value.query === "string" &&
    typeof value.message === "string" &&
    (value.game === null || isGameSummary(value.game)) &&
    Array.isArray(value.candidates) &&
    value.candidates.every(isGameSummary)
  );
}

function isGameRecommendationItem(
  value: unknown,
): value is GameRecommendationItem {
  return (
    isRecord(value) &&
    typeof value.similarity_score === "number" &&
    Number.isFinite(value.similarity_score) &&
    isStringArray(value.shared_genres) &&
    isStringArray(value.shared_categories) &&
    isStringArray(value.shared_tags) &&
    typeof value.explanation === "string" &&
    Array.isArray(value.ccu_history) &&
    value.ccu_history.every(isMonthlyCcuPoint) &&
    isGameSummary(value)
  );
}

function isCcuComparisonSeries(value: unknown): value is CcuComparisonSeries {
  return (
    isRecord(value) &&
    typeof value.app_id === "number" &&
    Number.isInteger(value.app_id) &&
    typeof value.name === "string" &&
    (value.role === "selected" || value.role === "recommended") &&
    typeof value.has_ccu_history === "boolean" &&
    typeof value.observed_months === "number" &&
    Number.isInteger(value.observed_months) &&
    Array.isArray(value.values) &&
    value.values.every(
      (item) =>
        item === null || (typeof item === "number" && Number.isFinite(item)),
    )
  );
}

function isGameRecommendationsResponse(
  value: unknown,
): value is GameRecommendationsResponse {
  return (
    isRecord(value) &&
    isGameSummary(value.selected_game) &&
    Array.isArray(value.recommendations) &&
    value.recommendations.every(isGameRecommendationItem) &&
    Array.isArray(value.selected_ccu_history) &&
    value.selected_ccu_history.every(isMonthlyCcuPoint) &&
    isRecord(value.ccu_comparison) &&
    isStringArray(value.ccu_comparison.months) &&
    Array.isArray(value.ccu_comparison.series) &&
    value.ccu_comparison.series.every(isCcuComparisonSeries) &&
    isStringArray(value.warnings)
  );
}

function isNullableInt(value: unknown): value is number | null {
  return (
    value === null ||
    (typeof value === "number" && Number.isInteger(value))
  );
}

function isNullableFiniteNumber(value: unknown): value is number | null {
  return (
    value === null ||
    (typeof value === "number" && Number.isFinite(value))
  );
}

function isNullableString(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function isDatasetStatistics(value: unknown): value is DatasetStatistics {
  return (
    isRecord(value) &&
    isNullableInt(value.consecutive_monthly_pairs) &&
    isNullableInt(value.distinct_games_with_pairs) &&
    isNullableString(value.input_month_min) &&
    isNullableString(value.input_month_max) &&
    isNullableString(value.target_month_min) &&
    isNullableString(value.target_month_max) &&
    isNullableInt(value.raw_monthly_observations) &&
    isNullableInt(value.raw_monthly_distinct_games) &&
    isNullableInt(value.dataset1_unique_games) &&
    isNullableInt(value.monthly_games_matching_dataset1) &&
    isNullableInt(value.monthly_games_without_dataset1_match) &&
    isNullableInt(value.genuine_zero_target_rows)
  );
}

function isCcuDistribution(value: unknown): value is CcuDistribution {
  return (
    isRecord(value) &&
    isNullableInt(value.count) &&
    isNullableInt(value.zero_count) &&
    isNullableFiniteNumber(value.zero_percent) &&
    isNullableFiniteNumber(value.mean) &&
    isNullableFiniteNumber(value.median) &&
    isNullableFiniteNumber(value.percentile_25) &&
    isNullableFiniteNumber(value.percentile_75) &&
    isNullableFiniteNumber(value.iqr) &&
    isNullableFiniteNumber(value.percentile_95) &&
    isNullableFiniteNumber(value.percentile_99) &&
    isNullableFiniteNumber(value.maximum) &&
    isNullableFiniteNumber(value.raw_skewness) &&
    isNullableFiniteNumber(value.log1p_skewness)
  );
}

function isMonthlyActivityPoint(value: unknown): value is MonthlyActivityPoint {
  return (
    isRecord(value) &&
    typeof value.month === "string" &&
    typeof value.observed_games === "number" &&
    Number.isInteger(value.observed_games) &&
    typeof value.pair_count === "number" &&
    Number.isInteger(value.pair_count) &&
    typeof value.mean_target_ccu === "number" &&
    Number.isFinite(value.mean_target_ccu) &&
    typeof value.median_target_ccu === "number" &&
    Number.isFinite(value.median_target_ccu)
  );
}

function isChronologicalSplit(value: unknown): value is ChronologicalSplit {
  return (
    isRecord(value) &&
    typeof value.split === "string" &&
    isNullableString(value.target_month_start) &&
    isNullableString(value.target_month_end) &&
    typeof value.row_count === "number" &&
    Number.isInteger(value.row_count) &&
    typeof value.game_count === "number" &&
    Number.isInteger(value.game_count)
  );
}

function isProductionModelMetadata(
  value: unknown,
): value is ProductionModelMetadata {
  return (
    isRecord(value) &&
    typeof value.model_name === "string" &&
    typeof value.feature_configuration === "string" &&
    typeof value.feature_count === "number" &&
    Number.isInteger(value.feature_count) &&
    isStringArray(value.feature_columns) &&
    typeof value.target_transformation === "string" &&
    typeof value.minimum_history_months === "number" &&
    Number.isInteger(value.minimum_history_months) &&
    typeof value.training_row_count === "number" &&
    Number.isInteger(value.training_row_count)
  );
}

function isOverviewResponse(value: unknown): value is OverviewResponse {
  return (
    isRecord(value) &&
    (value.dataset_statistics === null ||
      isDatasetStatistics(value.dataset_statistics)) &&
    (value.ccu_distribution === null ||
      isCcuDistribution(value.ccu_distribution)) &&
    Array.isArray(value.monthly_activity) &&
    value.monthly_activity.every(isMonthlyActivityPoint) &&
    Array.isArray(value.chronological_splits) &&
    value.chronological_splits.every(isChronologicalSplit) &&
    (value.production_model === null ||
      isProductionModelMetadata(value.production_model)) &&
    isStringArray(value.warnings)
  );
}

export async function checkApiHealth(
  signal?: AbortSignal,
): Promise<HealthResponse> {
  const payload = await requestJson(API.health, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });

  if (!isHealthResponse(payload)) {
    throw new ApiError(
      "The health endpoint returned an unexpected response shape.",
      "invalid_response",
      200,
    );
  }

  return payload;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value);
}

function isTrainingEligibility(value: unknown): value is TrainingEligibility {
  return (
    isRecord(value) &&
    isNullableInt(value.raw_monthly_observations) &&
    isNullableInt(value.valid_average_observations) &&
    isNullableInt(value.games_with_valid_observations) &&
    isNullableInt(value.inputs_meeting_min_history) &&
    isNullableInt(value.inputs_below_min_history) &&
    isNullableInt(value.eligible_training_examples) &&
    isNullableInt(value.unique_training_games) &&
    isNullableInt(value.genuine_zero_targets) &&
    isNullableInt(value.metadata_matched_games) &&
    isNullableInt(value.games_without_metadata_match) &&
    isNullableInt(value.internal_missing_next_month_gaps) &&
    isNullableInt(value.terminal_observations_without_next_month) &&
    isNullableInt(value.duplicate_appid_month_groups) &&
    isNullableInt(value.invalid_monthly_appid_rows) &&
    isNullableInt(value.invalid_month_rows)
  );
}

function isCcuGroupSummary(value: unknown): value is CcuGroupSummary {
  return (
    isRecord(value) &&
    typeof value.group === "string" &&
    typeof value.boundary === "string" &&
    isInteger(value.row_count) &&
    isFiniteNumber(value.input_ccu_min) &&
    isFiniteNumber(value.input_ccu_max) &&
    isFiniteNumber(value.target_mean) &&
    isFiniteNumber(value.target_median) &&
    isFiniteNumber(value.target_p25) &&
    isFiniteNumber(value.target_p75) &&
    typeof value.analysis_split === "string"
  );
}

function isMissingnessItem(value: unknown): value is MissingnessItem {
  return (
    isRecord(value) &&
    typeof value.feature === "string" &&
    isInteger(value.missing_count) &&
    isFiniteNumber(value.missing_percent) &&
    typeof value.dtype === "string"
  );
}

function isRowRetentionScenario(value: unknown): value is RowRetentionScenario {
  return (
    isRecord(value) &&
    typeof value.scenario === "string" &&
    isInteger(value.rows_available) &&
    isFiniteNumber(value.percent_of_dataset) &&
    isInteger(value.rows_not_available)
  );
}

function isCalendarSeasonalityPoint(
  value: unknown,
): value is CalendarSeasonalityPoint {
  return (
    isRecord(value) &&
    isInteger(value.month_number) &&
    typeof value.month_label === "string" &&
    isInteger(value.years_observed) &&
    isFiniteNumber(value.avg_observed_games) &&
    isFiniteNumber(value.mean_of_monthly_means) &&
    isFiniteNumber(value.mean_of_monthly_medians)
  );
}

function isFeatureCorrelationItem(
  value: unknown,
): value is FeatureCorrelationItem {
  return (
    isRecord(value) &&
    typeof value.feature === "string" &&
    isInteger(value.pair_count) &&
    isFiniteNumber(value.pearson_with_target) &&
    isFiniteNumber(value.spearman_with_target) &&
    typeof value.analysis_split === "string"
  );
}

function isExperimentalEvaluationRow(
  value: unknown,
): value is ExperimentalEvaluationRow {
  return (
    isRecord(value) &&
    typeof value.experiment_source === "string" &&
    typeof value.model_name === "string" &&
    typeof value.feature_configuration === "string" &&
    typeof value.target_transformation === "string" &&
    typeof value.split === "string" &&
    typeof value.cohort === "string" &&
    isNullableInt(value.row_count) &&
    isFiniteNumber(value.mae) &&
    isFiniteNumber(value.rmse) &&
    isFiniteNumber(value.r2) &&
    isFiniteNumber(value.median_absolute_error)
  );
}

function isFeatureImportanceItem(
  value: unknown,
): value is FeatureImportanceItem {
  return (
    isRecord(value) &&
    typeof value.feature === "string" &&
    isFiniteNumber(value.importance) &&
    typeof value.model_name === "string" &&
    typeof value.feature_configuration === "string" &&
    typeof value.target_transformation === "string" &&
    typeof value.experiment_source === "string"
  );
}

function isCcuGroupErrorRow(value: unknown): value is CcuGroupErrorRow {
  return (
    isRecord(value) &&
    typeof value.experiment_source === "string" &&
    typeof value.model_name === "string" &&
    typeof value.feature_configuration === "string" &&
    typeof value.target_transformation === "string" &&
    typeof value.split === "string" &&
    typeof value.cohort === "string" &&
    typeof value.ccu_group === "string" &&
    typeof value.boundary === "string" &&
    isInteger(value.row_count) &&
    isFiniteNumber(value.mae) &&
    isFiniteNumber(value.rmse) &&
    isFiniteNumber(value.r2) &&
    isFiniteNumber(value.median_absolute_error)
  );
}

function isMonthlyActualVsPredictedPoint(
  value: unknown,
): value is MonthlyActualVsPredictedPoint {
  return (
    isRecord(value) &&
    typeof value.month === "string" &&
    isInteger(value.observation_count) &&
    isFiniteNumber(value.mean_actual_ccu) &&
    isFiniteNumber(value.mean_predicted_ccu) &&
    isFiniteNumber(value.median_actual_ccu) &&
    isFiniteNumber(value.median_predicted_ccu) &&
    isFiniteNumber(value.mae) &&
    isFiniteNumber(value.median_absolute_error)
  );
}

function isCcuBandActualVsPredicted(
  value: unknown,
): value is CcuBandActualVsPredicted {
  return (
    isRecord(value) &&
    typeof value.band === "string" &&
    isInteger(value.observation_count) &&
    isFiniteNumber(value.mean_actual_ccu) &&
    isFiniteNumber(value.mean_predicted_ccu) &&
    isFiniteNumber(value.median_actual_ccu) &&
    isFiniteNumber(value.median_predicted_ccu) &&
    isFiniteNumber(value.mae) &&
    isFiniteNumber(value.median_absolute_error)
  );
}

function isResidualBucket(value: unknown): value is ResidualBucket {
  return (
    isRecord(value) &&
    typeof value.bucket === "string" &&
    isInteger(value.observation_count) &&
    isFiniteNumber(value.share_percent)
  );
}

function isPredictionComparisonSummary(
  value: unknown,
): value is PredictionComparisonSummary {
  return (
    isRecord(value) &&
    typeof value.experiment_source === "string" &&
    typeof value.model_name === "string" &&
    typeof value.target_transformation === "string" &&
    typeof value.split === "string" &&
    typeof value.cohort === "string" &&
    isInteger(value.total_observations) &&
    isFiniteNumber(value.mean_residual) &&
    isFiniteNumber(value.median_residual) &&
    isFiniteNumber(value.p10_residual) &&
    isFiniteNumber(value.p25_residual) &&
    isFiniteNumber(value.p75_residual) &&
    isFiniteNumber(value.p90_residual) &&
    isFiniteNumber(value.mae) &&
    isFiniteNumber(value.median_absolute_error) &&
    Array.isArray(value.monthly_series) &&
    value.monthly_series.every(isMonthlyActualVsPredictedPoint) &&
    Array.isArray(value.ccu_bands) &&
    value.ccu_bands.every(isCcuBandActualVsPredicted) &&
    Array.isArray(value.residual_buckets) &&
    value.residual_buckets.every(isResidualBucket)
  );
}

function isAnalysisResponse(value: unknown): value is AnalysisResponse {
  return (
    isRecord(value) &&
    (value.dataset_statistics === null ||
      isDatasetStatistics(value.dataset_statistics)) &&
    (value.training_eligibility === null ||
      isTrainingEligibility(value.training_eligibility)) &&
    (value.ccu_distribution === null ||
      isCcuDistribution(value.ccu_distribution)) &&
    Array.isArray(value.ccu_groups) &&
    value.ccu_groups.every(isCcuGroupSummary) &&
    Array.isArray(value.missingness) &&
    value.missingness.every(isMissingnessItem) &&
    Array.isArray(value.row_retention) &&
    value.row_retention.every(isRowRetentionScenario) &&
    Array.isArray(value.monthly_activity) &&
    value.monthly_activity.every(isMonthlyActivityPoint) &&
    Array.isArray(value.calendar_seasonality) &&
    value.calendar_seasonality.every(isCalendarSeasonalityPoint) &&
    Array.isArray(value.feature_correlations) &&
    value.feature_correlations.every(isFeatureCorrelationItem) &&
    Array.isArray(value.chronological_splits) &&
    value.chronological_splits.every(isChronologicalSplit) &&
    (value.production_model === null ||
      isProductionModelMetadata(value.production_model)) &&
    Array.isArray(value.experimental_evaluations) &&
    value.experimental_evaluations.every(isExperimentalEvaluationRow) &&
    Array.isArray(value.feature_importance) &&
    value.feature_importance.every(isFeatureImportanceItem) &&
    Array.isArray(value.ccu_group_errors) &&
    value.ccu_group_errors.every(isCcuGroupErrorRow) &&
    (value.prediction_comparison === null ||
      isPredictionComparisonSummary(value.prediction_comparison)) &&
    isStringArray(value.warnings)
  );
}

export async function fetchAnalysis(
  signal?: AbortSignal,
): Promise<AnalysisResponse> {
  const payload = await requestJson(
    API.analysis,
    {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    },
    CATALOG_TIMEOUT_MS,
  );

  if (!isAnalysisResponse(payload)) {
    throw new ApiError(
      "The analysis endpoint returned an unexpected response shape.",
      "invalid_response",
      200,
    );
  }

  return payload;
}

export async function fetchOverview(
  signal?: AbortSignal,
): Promise<OverviewResponse> {
  const payload = await requestJson(API.overview, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });

  if (!isOverviewResponse(payload)) {
    throw new ApiError(
      "The overview endpoint returned an unexpected response shape.",
      "invalid_response",
      200,
    );
  }

  return payload;
}

export async function predictNextMonth(
  body: PredictionRequestBody,
  signal?: AbortSignal,
): Promise<PredictionResponse> {
  const payload = await requestJson(API.predict, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
    signal,
  });

  if (!isPredictionResponse(payload)) {
    throw new ApiError(
      "The prediction endpoint returned an unexpected response shape.",
      "invalid_response",
      200,
    );
  }

  return payload;
}

export async function searchGames(
  query: string,
  signal?: AbortSignal,
): Promise<GameSearchResponse> {
  const trimmed = query.trim();
  const params = new URLSearchParams({ q: trimmed });
  const payload = await requestJson(
    `${API.gameSearch}?${params.toString()}`,
    {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    },
    CATALOG_TIMEOUT_MS,
  );

  if (!isGameSearchResponse(payload)) {
    throw new ApiError(
      "The game search endpoint returned an unexpected response shape.",
      "invalid_response",
      200,
    );
  }

  return payload;
}

export async function fetchGameRecommendations(
  appId: number,
  limit = 5,
  signal?: AbortSignal,
): Promise<GameRecommendationsResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  const payload = await requestJson(
    `${API.gameRecommendations(appId)}?${params.toString()}`,
    {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    },
    CATALOG_TIMEOUT_MS,
  );

  if (!isGameRecommendationsResponse(payload)) {
    throw new ApiError(
      "The recommendations endpoint returned an unexpected response shape.",
      "invalid_response",
      200,
    );
  }

  return payload;
}

function isComparisonPeriod(value: unknown): value is ComparisonPeriod {
  return (
    value === "6m" ||
    value === "12m" ||
    value === "24m" ||
    value === "36m" ||
    value === "all"
  );
}

function isMetadataOptionsResponse(
  value: unknown,
): value is MetadataOptionsResponse {
  return (
    isRecord(value) &&
    isStringArray(value.genres) &&
    isStringArray(value.categories) &&
    isStringArray(value.tags)
  );
}

function isPriceComparison(value: unknown): value is PriceComparison {
  return (
    isRecord(value) &&
    isFiniteNumber(value.input_price) &&
    isNullableFiniteNumber(value.recommended_price) &&
    isNullableFiniteNumber(value.difference) &&
    (value.direction === "lower" ||
      value.direction === "higher" ||
      value.direction === "same" ||
      value.direction === "unknown")
  );
}

function isLaunchDateComparison(value: unknown): value is LaunchDateComparison {
  return (
    isRecord(value) &&
    typeof value.input_launch_date === "string" &&
    isNullableString(value.recommended_launch_date) &&
    isNullableInt(value.difference_months) &&
    isNullableInt(value.difference_days) &&
    (value.relation === "earlier" ||
      value.relation === "later" ||
      value.relation === "same" ||
      value.relation === "unknown")
  );
}

function isProfileGameRecommendationItem(
  value: unknown,
): value is ProfileGameRecommendationItem {
  return (
    isRecord(value) &&
    isInteger(value.app_id) &&
    typeof value.name === "string" &&
    isNullableString(value.release_date) &&
    isNullableFiniteNumber(value.price) &&
    isStringArray(value.genres) &&
    isStringArray(value.categories) &&
    isStringArray(value.tags) &&
    typeof value.has_ccu_history === "boolean" &&
    isFiniteNumber(value.similarity_score) &&
    isStringArray(value.shared_genres) &&
    isStringArray(value.shared_categories) &&
    isStringArray(value.shared_tags) &&
    isStringArray(value.missing_from_recommended_genres) &&
    isStringArray(value.missing_from_recommended_categories) &&
    isStringArray(value.missing_from_recommended_tags) &&
    isStringArray(value.extra_in_recommended_genres) &&
    isStringArray(value.extra_in_recommended_categories) &&
    isStringArray(value.extra_in_recommended_tags) &&
    isPriceComparison(value.price_comparison) &&
    isLaunchDateComparison(value.launch_date_comparison) &&
    typeof value.explanation === "string" &&
    Array.isArray(value.ccu_history) &&
    value.ccu_history.every(isMonthlyCcuPoint)
  );
}

function isLifecycleCcuSeries(value: unknown): value is LifecycleCcuSeries {
  return (
    isRecord(value) &&
    isInteger(value.app_id) &&
    typeof value.name === "string" &&
    (value.role === "client" || value.role === "recommended") &&
    isNullableString(value.release_date) &&
    typeof value.has_ccu_history === "boolean" &&
    typeof value.has_release_date === "boolean" &&
    isInteger(value.observed_months) &&
    isInteger(value.skipped_pre_launch_months) &&
    Array.isArray(value.values) &&
    value.values.every(isNullableFiniteNumber)
  );
}

function isProfileRecommendationsResponse(
  value: unknown,
): value is ProfileRecommendationsResponse {
  return (
    isRecord(value) &&
    isRecord(value.input_profile) &&
    isNullableString(value.input_profile.game_name) &&
    typeof value.input_profile.launch_date === "string" &&
    isFiniteNumber(value.input_profile.price) &&
    isStringArray(value.input_profile.genres) &&
    isStringArray(value.input_profile.categories) &&
    isStringArray(value.input_profile.tags) &&
    Array.isArray(value.input_profile.monthly_ccu) &&
    value.input_profile.monthly_ccu.every(isMonthlyCcuPoint) &&
    isComparisonPeriod(value.comparison_period) &&
    Array.isArray(value.recommendations) &&
    value.recommendations.every(isProfileGameRecommendationItem) &&
    isRecord(value.ccu_comparison) &&
    isStringArray(value.ccu_comparison.months) &&
    Array.isArray(value.ccu_comparison.series) &&
    value.ccu_comparison.series.every(isCcuComparisonSeries) &&
    isRecord(value.lifecycle_ccu_comparison) &&
    isComparisonPeriod(value.lifecycle_ccu_comparison.period) &&
    Array.isArray(value.lifecycle_ccu_comparison.month_offsets) &&
    value.lifecycle_ccu_comparison.month_offsets.every(isInteger) &&
    isInteger(value.lifecycle_ccu_comparison.client_month_count) &&
    isNullableInt(
      value.lifecycle_ccu_comparison.all_recommended_common_max_offset,
    ) &&
    typeof value.lifecycle_ccu_comparison.coverage_note === "string" &&
    Array.isArray(value.lifecycle_ccu_comparison.series) &&
    value.lifecycle_ccu_comparison.series.every(isLifecycleCcuSeries) &&
    isStringArray(value.warnings)
  );
}

export async function fetchMetadataOptions(
  signal?: AbortSignal,
): Promise<MetadataOptionsResponse> {
  const payload = await requestJson(
    API.gameMetadataOptions,
    {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    },
    CATALOG_TIMEOUT_MS,
  );

  if (!isMetadataOptionsResponse(payload)) {
    throw new ApiError(
      "The metadata options endpoint returned an unexpected response shape.",
      "invalid_response",
      200,
    );
  }

  return payload;
}

export async function fetchProfileRecommendations(
  body: GameProfileRequest,
  signal?: AbortSignal,
): Promise<ProfileRecommendationsResponse> {
  const payload = await requestJson(
    API.profileRecommendations,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
      signal,
    },
    CATALOG_TIMEOUT_MS,
  );

  if (!isProfileRecommendationsResponse(payload)) {
    throw new ApiError(
      "The profile recommendations endpoint returned an unexpected response shape.",
      "invalid_response",
      200,
    );
  }

  return payload;
}
