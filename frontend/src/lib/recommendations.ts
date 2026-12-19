import type {
  CcuComparisonSeries,
  ComparisonPeriod,
  LaunchDateComparison,
  PriceComparison,
  ProfileGameRecommendationItem,
  ProfileRecommendationsResponse,
} from "./api";

export const SIMILARITY_WEIGHTS = {
  tags: 0.5,
  genres: 0.3,
  categories: 0.2,
} as const;

export type SimilarityFieldContribution = {
  field: "tags" | "genres" | "categories";
  label: string;
  weight: number;
  sharedCount: number;
  unionCount: number;
  jaccard: number;
  contribution: number;
};

/**
 * Returns official Steam CDN header image candidates for a valid Steam AppID.
 * Uses the exact `shared.akamai.steamstatic.com` host present in Dataset 1
 * (`data/raw/games.csv`) followed by Steam's classic CDN endpoint as fallback.
 */
export function buildSteamHeaderImageUrls(appId: number): string[] {
  if (!Number.isInteger(appId) || appId <= 0) {
    return [];
  }
  return [
    `https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/${appId}/header.jpg`,
    `https://cdn.akamai.steamstatic.com/steam/apps/${appId}/header.jpg`,
  ];
}

/**
 * Computes each metadata field's weighted Jaccard contribution using the exact
 * backend formula (tags 50%, genres 30%, categories 20%).
 */
export function computeSimilarityBreakdown(
  rec: ProfileGameRecommendationItem,
): SimilarityFieldContribution[] {
  const fields: ReadonlyArray<{
    field: "tags" | "genres" | "categories";
    label: string;
    weight: number;
    shared: number;
    clientOnly: number;
    peerOnly: number;
  }> = [
    {
      field: "tags",
      label: "Tags",
      weight: SIMILARITY_WEIGHTS.tags,
      shared: rec.shared_tags.length,
      clientOnly: rec.missing_from_recommended_tags.length,
      peerOnly: rec.extra_in_recommended_tags.length,
    },
    {
      field: "genres",
      label: "Genres",
      weight: SIMILARITY_WEIGHTS.genres,
      shared: rec.shared_genres.length,
      clientOnly: rec.missing_from_recommended_genres.length,
      peerOnly: rec.extra_in_recommended_genres.length,
    },
    {
      field: "categories",
      label: "Categories",
      weight: SIMILARITY_WEIGHTS.categories,
      shared: rec.shared_categories.length,
      clientOnly: rec.missing_from_recommended_categories.length,
      peerOnly: rec.extra_in_recommended_categories.length,
    },
  ];

  const activeWeight = fields.reduce((sum, item) => {
    const hasClientTokens = item.shared + item.clientOnly > 0;
    return hasClientTokens ? sum + item.weight : sum;
  }, 0);

  return fields.map((item) => {
    const unionCount = item.shared + item.clientOnly + item.peerOnly;
    const jaccard = unionCount > 0 ? item.shared / unionCount : 0;
    const hasClientTokens = item.shared + item.clientOnly > 0;
    const contribution =
      activeWeight > 0 && hasClientTokens
        ? (item.weight * jaccard) / activeWeight
        : 0;
    return {
      field: item.field,
      label: item.label,
      weight: item.weight,
      sharedCount: item.shared,
      unionCount,
      jaccard,
      contribution,
    };
  });
}

export type RestoredComparisonState = {
  gameName: string;
  launchDate: string;
  priceInput: string;
  genres: string[];
  categories: string[];
  tags: string[];
  comparisonPeriod: ComparisonPeriod;
  ccuByMonth: Record<string, string>;
  result: ProfileRecommendationsResponse;
};

export function buildComparisonStateFromProfile(
  response: ProfileRecommendationsResponse,
): RestoredComparisonState {
  const { input_profile, comparison_period } = response;
  const ccuByMonth: Record<string, string> = {};
  for (const point of input_profile.monthly_ccu) {
    ccuByMonth[point.month] = String(point.avg_players);
  }
  return {
    gameName: input_profile.game_name ?? "",
    launchDate: input_profile.launch_date,
    priceInput: String(input_profile.price),
    genres: [...input_profile.genres],
    categories: [...input_profile.categories],
    tags: [...input_profile.tags],
    comparisonPeriod: comparison_period,
    ccuByMonth,
    result: response,
  };
}

export const COMPARISON_PERIOD_OPTIONS: ReadonlyArray<{
  value: ComparisonPeriod;
  label: string;
  requiredMonths: number | null;
}> = [
  { value: "6m", label: "First 6 months", requiredMonths: 6 },
  { value: "12m", label: "First 12 months", requiredMonths: 12 },
  { value: "24m", label: "First 24 months", requiredMonths: 24 },
  { value: "36m", label: "First 36 months", requiredMonths: 36 },
  { value: "all", label: "All available post-launch months", requiredMonths: null },
];

export function parseIsoDate(isoDate: string): {
  year: number;
  month: number;
  day: number;
} | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(isoDate.trim());
  if (!match) {
    return null;
  }
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (
    !Number.isInteger(year) ||
    !Number.isInteger(month) ||
    !Number.isInteger(day) ||
    year < 1900 ||
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > 31
  ) {
    return null;
  }
  const check = new Date(Date.UTC(year, month - 1, day));
  if (
    check.getUTCFullYear() !== year ||
    check.getUTCMonth() !== month - 1 ||
    check.getUTCDate() !== day
  ) {
    return null;
  }
  return { year, month, day };
}

export function elapsedCompletedPostLaunchMonths(
  launchDateIso: string,
  referenceDate: Date = new Date(),
): number | null {
  const parsed = parseIsoDate(launchDateIso);
  if (!parsed) {
    return null;
  }
  const launchUtc = Date.UTC(parsed.year, parsed.month - 1, parsed.day);
  const refUtc = Date.UTC(
    referenceDate.getFullYear(),
    referenceDate.getMonth(),
    referenceDate.getDate(),
  );
  if (launchUtc >= refUtc) {
    return 0;
  }
  const launchMonthIdx = parsed.year * 12 + (parsed.month - 1);
  const currentMonthIdx =
    referenceDate.getFullYear() * 12 + referenceDate.getMonth();
  return Math.max(0, currentMonthIdx - launchMonthIdx);
}

export function isComparisonPeriodSupported(
  period: ComparisonPeriod,
  elapsedMonths: number | null,
): boolean {
  if (elapsedMonths === null || elapsedMonths < 1) {
    return false;
  }
  const option = COMPARISON_PERIOD_OPTIONS.find((item) => item.value === period);
  if (!option || option.requiredMonths === null) {
    return true;
  }
  return elapsedMonths >= option.requiredMonths;
}

export function pickSupportedComparisonPeriod(
  current: ComparisonPeriod,
  elapsedMonths: number | null,
): ComparisonPeriod {
  if (isComparisonPeriodSupported(current, elapsedMonths)) {
    return current;
  }
  if (elapsedMonths === null || elapsedMonths < 1) {
    return "6m";
  }
  return "all";
}

export function buildExpectedPostLaunchMonths(
  launchDateIso: string,
  period: ComparisonPeriod,
  referenceDate: Date = new Date(),
): Array<{ offset: number; month: string }> {
  const parsed = parseIsoDate(launchDateIso);
  const elapsed = elapsedCompletedPostLaunchMonths(launchDateIso, referenceDate);
  if (!parsed || elapsed === null || elapsed < 1) {
    return [];
  }
  const option = COMPARISON_PERIOD_OPTIONS.find((item) => item.value === period);
  if (option?.requiredMonths !== null && option?.requiredMonths !== undefined) {
    if (elapsed < option.requiredMonths) {
      return [];
    }
  }
  const count =
    option?.requiredMonths !== null && option?.requiredMonths !== undefined
      ? option.requiredMonths
      : elapsed;
  const startIdx = parsed.year * 12 + (parsed.month - 1);
  return Array.from({ length: count }, (_, offset) => {
    const idx = startIdx + offset;
    const year = Math.floor(idx / 12);
    const monthNum = (idx % 12) + 1;
    return {
      offset,
      month: `${String(year)}-${String(monthNum).padStart(2, "0")}`,
    };
  });
}

const USD_FORMATTER = new Intl.NumberFormat("en", {
  style: "currency",
  currency: "USD",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

export function describeSeriesSummary(series: CcuComparisonSeries): string {
  if (!series.has_ccu_history) {
    return "No CCU history";
  }
  return `${series.observed_months} observed month${series.observed_months === 1 ? "" : "s"}`;
}

export function formatPriceUsd(price: number | null): string {
  if (price === null || !Number.isFinite(price)) {
    return "Unknown";
  }
  if (price === 0) {
    return "Free ($0.00)";
  }
  return USD_FORMATTER.format(price);
}

export function describePriceComparison(comparison: PriceComparison): string {
  if (comparison.recommended_price === null || comparison.difference === null) {
    return "Dataset price unavailable";
  }
  if (comparison.direction === "same") {
    return `Same price (${formatPriceUsd(comparison.recommended_price)})`;
  }
  const absDiff = USD_FORMATTER.format(Math.abs(comparison.difference));
  const relation = comparison.direction === "lower" ? "lower" : "higher";
  return `${absDiff} ${relation} than your game`;
}

export function describeLaunchDateComparison(
  comparison: LaunchDateComparison,
): string {
  if (
    comparison.recommended_launch_date === null ||
    comparison.difference_days === null ||
    comparison.difference_months === null
  ) {
    return "Release date unavailable";
  }
  if (comparison.relation === "same") {
    return "Same launch date as your game";
  }
  const absMonths = Math.abs(comparison.difference_months);
  const absDays = Math.abs(comparison.difference_days);
  const relation = comparison.relation === "earlier" ? "earlier" : "later";
  if (absMonths === 0) {
    return `${absDays} day${absDays === 1 ? "" : "s"} ${relation} than your game`;
  }
  return `${absMonths} month${absMonths === 1 ? "" : "s"} ${relation} than your game`;
}

export function formatComparisonPeriodLabel(period: ComparisonPeriod): string {
  return (
    COMPARISON_PERIOD_OPTIONS.find((item) => item.value === period)?.label ??
    period
  );
}
