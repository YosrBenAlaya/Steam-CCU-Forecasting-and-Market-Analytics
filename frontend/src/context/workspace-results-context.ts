import { createContext, useContext } from "react";
import type {
  GameRecommendationsResponse,
  PredictionRequestBody,
  PredictionResponse,
  ProfileRecommendationsResponse,
} from "../lib/api";

export const WORKSPACE_RESULTS_STORAGE_KEY = "ccu-workspace-results-v1";
export const WORKSPACE_RESULTS_TTL_MS = 24 * 60 * 60 * 1000;

export type StoredForecastResult = {
  request: PredictionRequestBody;
  response: PredictionResponse;
  generatedAt: string;
};

export type StoredProfileRecommendationResult = {
  kind: "profile";
  response: ProfileRecommendationsResponse;
  generatedAt: string;
};

export type StoredLegacyRecommendationResult = {
  response: GameRecommendationsResponse;
  generatedAt: string;
};

export type StoredRecommendationResult =
  | StoredProfileRecommendationResult
  | StoredLegacyRecommendationResult;

export function isStoredProfileRecommendation(
  value: StoredRecommendationResult | null | undefined,
): value is StoredProfileRecommendationResult {
  return (
    value !== null &&
    value !== undefined &&
    "kind" in value &&
    value.kind === "profile"
  );
}

export type WorkspaceResultsSnapshot = {
  forecast: StoredForecastResult | null;
  recommendation: StoredRecommendationResult | null;
};

export type WorkspaceResultsContextValue = {
  latestForecast: StoredForecastResult | null;
  latestRecommendation: StoredRecommendationResult | null;
  saveForecast: (
    request: PredictionRequestBody,
    response: PredictionResponse,
  ) => void;
  saveRecommendation: (response: GameRecommendationsResponse) => void;
  saveProfileRecommendation: (response: ProfileRecommendationsResponse) => void;
  clearResults: () => void;
};

export const WorkspaceResultsContext =
  createContext<WorkspaceResultsContextValue | null>(null);

export function useWorkspaceResults(): WorkspaceResultsContextValue {
  const value = useContext(WorkspaceResultsContext);
  if (!value) {
    throw new Error(
      "useWorkspaceResults must be used within WorkspaceResultsProvider.",
    );
  }
  return value;
}

export function useOptionalWorkspaceResults(): WorkspaceResultsContextValue | null {
  return useContext(WorkspaceResultsContext);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isFreshTimestamp(value: unknown, nowMs: number): value is string {
  if (typeof value !== "string" || !value.trim()) {
    return false;
  }
  const parsed = Date.parse(value);
  if (!Number.isFinite(parsed)) {
    return false;
  }
  const ageMs = nowMs - parsed;
  return ageMs >= -60_000 && ageMs <= WORKSPACE_RESULTS_TTL_MS;
}

function isValidPredictionRequest(
  value: unknown,
): value is PredictionRequestBody {
  return (
    isRecord(value) &&
    typeof value.game_name === "string" &&
    value.game_name.trim().length > 0 &&
    Array.isArray(value.observations) &&
    value.observations.every(
      (item) =>
        isRecord(item) &&
        typeof item.month === "string" &&
        typeof item.avg_players === "number" &&
        Number.isFinite(item.avg_players) &&
        item.avg_players >= 0,
    )
  );
}

function isValidPredictionResponse(value: unknown): value is PredictionResponse {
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

function isValidGameSummary(value: unknown): boolean {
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

function isValidMonthlyPoint(value: unknown): boolean {
  return (
    isRecord(value) &&
    typeof value.month === "string" &&
    typeof value.avg_players === "number" &&
    Number.isFinite(value.avg_players)
  );
}

function isValidNullableNumber(value: unknown): boolean {
  return (
    value === null || (typeof value === "number" && Number.isFinite(value))
  );
}

function isValidNullableInt(value: unknown): boolean {
  return (
    value === null || (typeof value === "number" && Number.isInteger(value))
  );
}

function isValidNullableString(value: unknown): boolean {
  return value === null || typeof value === "string";
}

function isValidComparisonPeriod(value: unknown): boolean {
  return (
    value === "6m" ||
    value === "12m" ||
    value === "24m" ||
    value === "36m" ||
    value === "all"
  );
}

function isValidCcuComparison(value: unknown): boolean {
  return (
    isRecord(value) &&
    isStringArray(value.months) &&
    Array.isArray(value.series) &&
    value.series.every(
      (series) =>
        isRecord(series) &&
        typeof series.app_id === "number" &&
        Number.isInteger(series.app_id) &&
        typeof series.name === "string" &&
        (series.role === "selected" || series.role === "recommended") &&
        typeof series.has_ccu_history === "boolean" &&
        typeof series.observed_months === "number" &&
        Number.isInteger(series.observed_months) &&
        Array.isArray(series.values) &&
        series.values.every(isValidNullableNumber),
    )
  );
}

function isValidPriceComparison(value: unknown): boolean {
  return (
    isRecord(value) &&
    typeof value.input_price === "number" &&
    Number.isFinite(value.input_price) &&
    isValidNullableNumber(value.recommended_price) &&
    isValidNullableNumber(value.difference) &&
    (value.direction === "lower" ||
      value.direction === "higher" ||
      value.direction === "same" ||
      value.direction === "unknown")
  );
}

function isValidLaunchDateComparison(value: unknown): boolean {
  return (
    isRecord(value) &&
    typeof value.input_launch_date === "string" &&
    isValidNullableString(value.recommended_launch_date) &&
    isValidNullableInt(value.difference_months) &&
    isValidNullableInt(value.difference_days) &&
    (value.relation === "earlier" ||
      value.relation === "later" ||
      value.relation === "same" ||
      value.relation === "unknown")
  );
}

function isValidProfileRecommendationsResponse(
  value: unknown,
): value is ProfileRecommendationsResponse {
  return (
    isRecord(value) &&
    isRecord(value.input_profile) &&
    isValidNullableString(value.input_profile.game_name) &&
    typeof value.input_profile.launch_date === "string" &&
    typeof value.input_profile.price === "number" &&
    Number.isFinite(value.input_profile.price) &&
    isStringArray(value.input_profile.genres) &&
    isStringArray(value.input_profile.categories) &&
    isStringArray(value.input_profile.tags) &&
    Array.isArray(value.input_profile.monthly_ccu) &&
    value.input_profile.monthly_ccu.every(isValidMonthlyPoint) &&
    isValidComparisonPeriod(value.comparison_period) &&
    Array.isArray(value.recommendations) &&
    value.recommendations.every(
      (item) =>
        isRecord(item) &&
        isValidGameSummary(item) &&
        isValidNullableString(item.release_date) &&
        isValidNullableNumber(item.price) &&
        typeof item.similarity_score === "number" &&
        Number.isFinite(item.similarity_score) &&
        isStringArray(item.shared_genres) &&
        isStringArray(item.shared_categories) &&
        isStringArray(item.shared_tags) &&
        isStringArray(item.missing_from_recommended_genres) &&
        isStringArray(item.missing_from_recommended_categories) &&
        isStringArray(item.missing_from_recommended_tags) &&
        isStringArray(item.extra_in_recommended_genres) &&
        isStringArray(item.extra_in_recommended_categories) &&
        isStringArray(item.extra_in_recommended_tags) &&
        isValidPriceComparison(item.price_comparison) &&
        isValidLaunchDateComparison(item.launch_date_comparison) &&
        typeof item.explanation === "string" &&
        Array.isArray(item.ccu_history) &&
        item.ccu_history.every(isValidMonthlyPoint),
    ) &&
    isValidCcuComparison(value.ccu_comparison) &&
    isRecord(value.lifecycle_ccu_comparison) &&
    isValidComparisonPeriod(value.lifecycle_ccu_comparison.period) &&
    Array.isArray(value.lifecycle_ccu_comparison.month_offsets) &&
    value.lifecycle_ccu_comparison.month_offsets.every(
      (offset) => typeof offset === "number" && Number.isInteger(offset),
    ) &&
    typeof value.lifecycle_ccu_comparison.client_month_count === "number" &&
    Number.isInteger(value.lifecycle_ccu_comparison.client_month_count) &&
    isValidNullableInt(
      value.lifecycle_ccu_comparison.all_recommended_common_max_offset,
    ) &&
    typeof value.lifecycle_ccu_comparison.coverage_note === "string" &&
    Array.isArray(value.lifecycle_ccu_comparison.series) &&
    value.lifecycle_ccu_comparison.series.every(
      (series) =>
        isRecord(series) &&
        typeof series.app_id === "number" &&
        Number.isInteger(series.app_id) &&
        typeof series.name === "string" &&
        (series.role === "client" || series.role === "recommended") &&
        isValidNullableString(series.release_date) &&
        typeof series.has_ccu_history === "boolean" &&
        typeof series.has_release_date === "boolean" &&
        typeof series.observed_months === "number" &&
        Number.isInteger(series.observed_months) &&
        typeof series.skipped_pre_launch_months === "number" &&
        Number.isInteger(series.skipped_pre_launch_months) &&
        Array.isArray(series.values) &&
        series.values.every(isValidNullableNumber),
    ) &&
    isStringArray(value.warnings)
  );
}

function isValidRecommendationsResponse(
  value: unknown,
): value is GameRecommendationsResponse {
  return (
    isRecord(value) &&
    isValidGameSummary(value.selected_game) &&
    Array.isArray(value.recommendations) &&
    value.recommendations.every(
      (item) =>
        isRecord(item) &&
        isValidGameSummary(item) &&
        typeof item.similarity_score === "number" &&
        Number.isFinite(item.similarity_score) &&
        isStringArray(item.shared_genres) &&
        isStringArray(item.shared_categories) &&
        isStringArray(item.shared_tags) &&
        typeof item.explanation === "string" &&
        Array.isArray(item.ccu_history) &&
        item.ccu_history.every(isValidMonthlyPoint),
    ) &&
    Array.isArray(value.selected_ccu_history) &&
    value.selected_ccu_history.every(isValidMonthlyPoint) &&
    isValidCcuComparison(value.ccu_comparison) &&
    isStringArray(value.warnings)
  );
}

export function parseStoredSnapshot(
  raw: string | null,
  nowMs = Date.now(),
): WorkspaceResultsSnapshot {
  if (!raw) {
    return { forecast: null, recommendation: null };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw) as unknown;
  } catch {
    return { forecast: null, recommendation: null };
  }

  if (!isRecord(parsed)) {
    return { forecast: null, recommendation: null };
  }

  const rawForecast = parsed.forecast;
  const forecast: StoredForecastResult | null =
    isRecord(rawForecast) &&
    isValidPredictionRequest(rawForecast.request) &&
    isValidPredictionResponse(rawForecast.response) &&
    isFreshTimestamp(rawForecast.generatedAt, nowMs)
      ? {
          request: rawForecast.request,
          response: rawForecast.response,
          generatedAt: rawForecast.generatedAt,
        }
      : null;

  const rawRec = parsed.recommendation;
  let recommendation: StoredRecommendationResult | null = null;
  if (isRecord(rawRec) && isFreshTimestamp(rawRec.generatedAt, nowMs)) {
    if (
      rawRec.kind === "profile" &&
      isValidProfileRecommendationsResponse(rawRec.response)
    ) {
      recommendation = {
        kind: "profile",
        response: rawRec.response,
        generatedAt: rawRec.generatedAt,
      };
    } else if (isValidRecommendationsResponse(rawRec.response)) {
      recommendation = {
        response: rawRec.response,
        generatedAt: rawRec.generatedAt,
      };
    }
  }

  return { forecast, recommendation };
}

export function readStoredWorkspaceResults(): WorkspaceResultsSnapshot {
  try {
    if (typeof sessionStorage === "undefined") {
      return { forecast: null, recommendation: null };
    }
    const raw = sessionStorage.getItem(WORKSPACE_RESULTS_STORAGE_KEY);
    const snapshot = parseStoredSnapshot(raw);
    if (raw && !snapshot.forecast && !snapshot.recommendation) {
      sessionStorage.removeItem(WORKSPACE_RESULTS_STORAGE_KEY);
    }
    return snapshot;
  } catch {
    return { forecast: null, recommendation: null };
  }
}

export function writeStoredWorkspaceResults(
  snapshot: WorkspaceResultsSnapshot,
): void {
  try {
    if (typeof sessionStorage === "undefined") {
      return;
    }
    if (!snapshot.forecast && !snapshot.recommendation) {
      sessionStorage.removeItem(WORKSPACE_RESULTS_STORAGE_KEY);
      return;
    }
    sessionStorage.setItem(
      WORKSPACE_RESULTS_STORAGE_KEY,
      JSON.stringify(snapshot),
    );
  } catch {
    /* Stored results remain in memory when sessionStorage is unavailable. */
  }
}
