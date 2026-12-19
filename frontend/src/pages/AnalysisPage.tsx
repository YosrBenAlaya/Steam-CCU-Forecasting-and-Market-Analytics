import { useEffect, useRef, useState } from "react";
import {
  ActualVsPredictedChart,
  CalendarSeasonalityChart,
  CcuDistributionChart,
  ResidualBucketsChart,
} from "../components/AnalysisCharts";
import { ChronologicalSplitsChart } from "../components/OverviewCharts";
import {
  PageHeader,
  Panel,
  PanelTitle,
  StatusLabel,
} from "../components/ui";
import {
  ApiError,
  fetchAnalysis,
  type AnalysisResponse,
} from "../lib/api";

const VIEWS = [
  {
    id: "understanding",
    step: "01",
    label: "1. Data Understanding",
    short: "Data Understanding",
    activeClass: "border-steam-blue/60 border-b-2 border-b-steam-blue bg-steam-blue/10 text-ink",
    badgeClass: "text-steam-blue",
  },
  {
    id: "preprocessing",
    step: "02",
    label: "2. Data Preprocessing",
    short: "Data Preprocessing",
    activeClass: "border-steam-cyan/60 border-b-2 border-b-steam-cyan bg-steam-cyan/10 text-ink",
    badgeClass: "text-steam-cyan",
  },
  {
    id: "eda",
    step: "03",
    label: "3. Exploratory Data Analysis",
    short: "EDA",
    activeClass: "border-steam-green/60 border-b-2 border-b-steam-green bg-steam-green/10 text-ink",
    badgeClass: "text-steam-green",
  },
  {
    id: "features",
    step: "04",
    label: "4. Feature Engineering",
    short: "Feature Engineering",
    activeClass: "border-steam-purple/60 border-b-2 border-b-steam-purple bg-steam-purple/10 text-ink",
    badgeClass: "text-steam-purple",
  },
  {
    id: "preparation",
    step: "05",
    label: "5. Dataset Preparation",
    short: "Dataset Preparation",
    activeClass: "border-steam-orange/60 border-b-2 border-b-steam-orange bg-steam-orange/10 text-ink",
    badgeClass: "text-steam-orange",
  },
  {
    id: "evaluation",
    step: "06",
    label: "6. Model Evaluation",
    short: "Model Evaluation",
    activeClass: "border-steam-blue/60 border-b-2 border-b-steam-blue bg-steam-blue/10 text-ink",
    badgeClass: "text-steam-blue",
  },
] as const;

export type ViewId = (typeof VIEWS)[number]["id"];

interface AnalysisPageProps {
  initialData?: AnalysisResponse | null;
  initialView?: ViewId;
}

const FEATURE_ROLE_GROUPS: ReadonlyArray<{
  label: string;
  tone: string;
  dot: string;
  border: string;
  match: (col: string) => boolean;
}> = [
  {
    label: "Level & lag",
    tone: "border-steam-cyan/30 bg-steam-cyan/10 text-steam-cyan",
    dot: "bg-steam-cyan",
    border: "border-t-steam-cyan/70",
    match: (col: string) =>
      col === "input_avg_players" || col === "lag_1_avg_players",
  },
  {
    label: "Momentum & rolling",
    tone: "border-steam-green/30 bg-steam-green/10 text-steam-green",
    dot: "bg-steam-green",
    border: "border-t-steam-green/70",
    match: (col: string) =>
      col.startsWith("change_") ||
      col.startsWith("pct_change_") ||
      col.startsWith("mean_") ||
      col.startsWith("trend_"),
  },
  {
    label: "Target-month seasonality",
    tone: "border-steam-orange/30 bg-steam-orange/10 text-steam-orange",
    dot: "bg-steam-orange",
    border: "border-t-steam-orange/70",
    match: (col: string) =>
      col.includes("month_sin") || col.includes("month_cos"),
  },
];

function StatusPill({
  tone,
  children,
}: {
  tone: "loading" | "connected" | "unavailable" | "neutral";
  children: string;
}) {
  const config = {
    loading: {
      pill: "border-steam-blue/35 bg-steam-blue/10 text-steam-blue",
      dot: "bg-steam-blue",
    },
    connected: {
      pill: "border-steam-green/35 bg-steam-green/10 text-steam-green",
      dot: "bg-steam-green",
    },
    unavailable: {
      pill: "border-steam-orange/35 bg-steam-orange/10 text-steam-orange",
      dot: "bg-steam-orange",
    },
    neutral: {
      pill: "border-line bg-raised/70 text-muted",
      dot: "bg-faint",
    },
  }[tone];

  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[0.65rem] font-semibold tracking-[0.08em] uppercase ${config.pill}`}
    >
      <span className={`size-1.5 rounded-full ${config.dot}`} />
      {children}
    </span>
  );
}

function CohortBadge({
  tone,
  children,
}: {
  tone: "blue" | "cyan" | "green" | "orange" | "purple";
  children: string;
}) {
  const cls = {
    blue: "border-steam-blue/30 bg-steam-blue/10 text-steam-blue",
    cyan: "border-steam-cyan/30 bg-steam-cyan/10 text-steam-cyan",
    green: "border-steam-green/30 bg-steam-green/10 text-steam-green",
    orange: "border-steam-orange/30 bg-steam-orange/10 text-steam-orange",
    purple: "border-steam-purple/30 bg-steam-purple/10 text-steam-purple",
  }[tone];
  return (
    <span
      className={`inline-flex shrink-0 items-center rounded border px-1.5 py-0.5 font-mono text-[0.62rem] font-semibold tracking-[0.06em] uppercase ${cls}`}
    >
      {children}
    </span>
  );
}

function CorrelationBar({ value }: { value: number | null | undefined }) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return null;
  }
  const clamped = Math.max(-1, Math.min(1, value));
  const widthPct = Math.abs(clamped) * 50;
  const isPositive = clamped >= 0;
  return (
    <div
      className="relative h-1.5 w-20 overflow-hidden rounded-sm bg-raised/90"
      aria-hidden="true"
    >
      <span className="absolute top-0 bottom-0 left-1/2 w-px bg-line" />
      <span
        className={`absolute top-0 bottom-0 rounded-xs ${
          isPositive ? "bg-steam-blue" : "bg-steam-orange"
        }`}
        style={
          isPositive
            ? { left: "50%", width: `${widthPct}%` }
            : { right: "50%", width: `${widthPct}%` }
        }
      />
    </div>
  );
}

function formatInt(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return Math.round(value).toLocaleString("en-US");
}

function formatDecimal(
  value: number | null | undefined,
  digits = 3,
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return value.toFixed(digits);
}

function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return `${value.toFixed(1)}%`;
}

function UnavailablePanel({
  title,
  detail,
  message,
}: {
  title: string;
  detail: string;
  message: string;
}) {
  return (
    <Panel className="p-5">
      <PanelTitle
        title={title}
        detail={detail}
        action={<StatusLabel>Unavailable</StatusLabel>}
      />
      <p className="mt-4 rounded-lg border border-dashed border-line bg-canvas/45 px-4 py-6 text-sm text-muted">
        {message}
      </p>
    </Panel>
  );
}

export function AnalysisPage({
  initialData,
  initialView = "understanding",
}: AnalysisPageProps = {}) {
  const hasInitialData = initialData !== undefined;
  const [view, setView] = useState<ViewId>(initialView);
  const [data, setData] = useState<AnalysisResponse | null>(
    initialData ?? null,
  );
  const [loading, setLoading] = useState<boolean>(!hasInitialData);
  const [error, setError] = useState<string | null>(null);
  const [reloadCount, setReloadCount] = useState(0);
  const abortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (hasInitialData && reloadCount === 0) {
      return;
    }

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    async function loadAnalysis() {
      setLoading(true);
      setError(null);
      try {
        const response = await fetchAnalysis(controller.signal);
        if (
          controller.signal.aborted ||
          abortControllerRef.current !== controller
        ) {
          return;
        }
        setData(response);
      } catch (err: unknown) {
        if (
          controller.signal.aborted ||
          abortControllerRef.current !== controller ||
          (err instanceof DOMException && err.name === "AbortError")
        ) {
          return;
        }
        if (err instanceof ApiError || err instanceof Error) {
          setError(err.message);
        } else {
          setError("Unable to load analysis data from the backend.");
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          setLoading(false);
        }
      }
    }

    void loadAnalysis();

    return () => {
      controller.abort();
    };
  }, [hasInitialData, reloadCount]);

  const datasetStats = data?.dataset_statistics ?? null;
  const eligibility = data?.training_eligibility ?? null;
  const distribution = data?.ccu_distribution ?? null;
  const productionModel = data?.production_model ?? null;
  const comparison = data?.prediction_comparison ?? null;
  const warnings = data?.warnings ?? [];

  const featureColumns = productionModel?.feature_columns ?? [];
  const groupedProductionFeatures = FEATURE_ROLE_GROUPS.map((group) => ({
    ...group,
    columns: featureColumns.filter(group.match),
  })).filter((group) => group.columns.length > 0);
  const ungroupedFeatures = featureColumns.filter(
    (col) => !FEATURE_ROLE_GROUPS.some((group) => group.match(col)),
  );
  if (ungroupedFeatures.length > 0) {
    groupedProductionFeatures.push({
      label: "Other features",
      tone: "border-line bg-raised/60 text-muted",
      dot: "bg-faint",
      border: "border-t-line",
      match: () => true,
      columns: ungroupedFeatures,
    });
  }

  // Exclude unreliable listed-release game_age_months from primary correlation rows.
  const reliableCorrelations = (data?.feature_correlations ?? []).filter(
    (item) => item.feature !== "game_age_months",
  );
  const hasGameAgeCorrelation = (data?.feature_correlations ?? []).some(
    (item) => item.feature === "game_age_months",
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-line pb-5">
        <div className="min-w-0 flex-1 [&>header]:mb-0">
          <PageHeader
            kicker="Administrator"
            title="Data analysis"
            lede="Results-focused audit of dataset cohorts, preprocessing checks, EDA distributions, feature signals, chronological splits, and experimental test error diagnostics."
          />
        </div>
        <div className="flex shrink-0 items-center gap-2 rounded-lg border border-line bg-panel px-2.5 py-2">
          {loading ? (
            <StatusPill tone="loading">Loading artifacts</StatusPill>
          ) : error ? (
            <StatusPill tone="unavailable">Unavailable</StatusPill>
          ) : (
            <StatusPill tone="connected">Connected</StatusPill>
          )}
          <button
            type="button"
            disabled={loading}
            onClick={() => setReloadCount((prev) => prev + 1)}
            className="cursor-pointer rounded-md border border-line bg-raised px-3 py-1.5 text-xs font-medium text-ink transition hover:border-steam-blue/50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Loading..." : "Refresh"}
          </button>
        </div>
      </div>

      {loading && !data ? (
        <Panel className="p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-sm font-medium text-ink">
                Loading precomputed analysis artifacts
              </p>
              <p className="mt-1 text-xs text-muted">
                Aggregating saved EDA summaries and experimental diagnostics
                from /api/analysis.
              </p>
            </div>
            <StatusPill tone="loading">Fetching /api/analysis</StatusPill>
          </div>
        </Panel>
      ) : null}

      {error ? (
        <Panel className="border-steam-orange/35 bg-steam-orange/5 p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-sm font-medium text-ink">
                Analysis endpoint unavailable
              </p>
              <p className="mt-1 text-xs text-muted">{error}</p>
            </div>
            <button
              type="button"
              onClick={() => setReloadCount((prev) => prev + 1)}
              className="cursor-pointer rounded-md border border-steam-orange/45 bg-steam-orange/15 px-3.5 py-1.5 text-xs font-medium text-ink transition hover:bg-steam-orange/25"
            >
              Retry analysis
            </button>
          </div>
        </Panel>
      ) : null}

      {warnings.length > 0 ? (
        <Panel className="border-steam-blue/30 bg-steam-blue/5 p-4">
          <p className="font-mono text-[0.68rem] font-semibold tracking-[0.12em] text-steam-blue uppercase">
            Backend notices ({warnings.length})
          </p>
          <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-muted">
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </Panel>
      ) : null}

      <nav
        aria-label="Data analysis sections"
        className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6"
        role="tablist"
      >
        {VIEWS.map((item) => {
          const selected = view === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              id={`tab-${item.id}`}
              aria-selected={selected}
              aria-controls={`panel-${item.id}`}
              onClick={() => setView(item.id)}
              className={`cursor-pointer rounded-lg border px-3 py-2.5 text-left transition ${
                selected
                  ? `${item.activeClass} shadow-sm`
                  : "border-line bg-panel/70 text-muted hover:bg-raised hover:text-ink"
              }`}
            >
              <span className="sr-only">{item.label}</span>
              <span
                aria-hidden="true"
                className={`block font-mono text-[0.64rem] font-semibold tracking-[0.1em] ${
                  selected ? item.badgeClass : "text-faint"
                }`}
              >
                STAGE {item.step}
              </span>
              <span
                aria-hidden="true"
                className="mt-0.5 block truncate text-xs font-semibold"
              >
                {item.short}
              </span>
            </button>
          );
        })}
      </nav>

      <div
        role="tabpanel"
        id={`panel-${view}`}
        aria-labelledby={`tab-${view}`}
        className="space-y-5"
      >
        {view === "understanding" ? (
          <>
            {datasetStats || eligibility ? (
              <Panel className="border-t-2 border-t-steam-blue p-5">
                <PanelTitle
                  title="Dataset sources & cohort definitions"
                  detail="EDA tables below describe the 590,531 adjacent-month pairs, distinct from the 538,735 six-month-eligible forecasting examples."
                  action={<StatusLabel>Verified cohorts</StatusLabel>}
                />
                <div className="mt-4 overflow-x-auto rounded-lg border border-line bg-canvas/45">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-line bg-rail text-[0.66rem] font-semibold tracking-[0.1em] text-faint uppercase">
                        <th className="px-4 py-2.5">Dataset / cohort</th>
                        <th className="px-3 py-2.5">Type</th>
                        <th className="px-3 py-2.5 text-right">Rows</th>
                        <th className="px-3 py-2.5 text-right">Games</th>
                        <th className="px-4 py-2.5">Role</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line/60 text-muted">
                      <tr className="hover:bg-raised/40">
                        <td className="px-4 py-3 font-medium text-ink">
                          Dataset 2 — Raw monthly observations
                        </td>
                        <td className="px-3 py-3">
                          <CohortBadge tone="blue">Source</CohortBadge>
                        </td>
                        <td className="px-3 py-3 text-right font-mono font-semibold text-ink tabular-nums">
                          {formatInt(datasetStats?.raw_monthly_observations)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono text-ink tabular-nums">
                          {formatInt(datasetStats?.raw_monthly_distinct_games)}
                        </td>
                        <td className="px-4 py-3">
                          Primary time-series source (
                          <span className="font-mono text-ink">
                            {datasetStats?.input_month_min ?? "2012-07"}
                          </span>{" "}
                          to{" "}
                          <span className="font-mono text-ink">
                            {datasetStats?.target_month_max ?? "2025-09"}
                          </span>
                          ).
                        </td>
                      </tr>
                      <tr className="hover:bg-raised/40">
                        <td className="px-4 py-3 font-medium text-ink">
                          Adjacent-month pairs (EDA cohort)
                        </td>
                        <td className="px-3 py-3">
                          <CohortBadge tone="cyan">EDA</CohortBadge>
                        </td>
                        <td className="px-3 py-3 text-right font-mono font-semibold text-ink tabular-nums">
                          {formatInt(datasetStats?.consecutive_monthly_pairs)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono text-ink tabular-nums">
                          {formatInt(datasetStats?.distinct_games_with_pairs)}
                        </td>
                        <td className="px-4 py-3">
                          Exact t → t+1 pairs backing missingness, distribution,
                          and correlation tables.
                        </td>
                      </tr>
                      <tr className="hover:bg-raised/40">
                        <td className="px-4 py-3 font-medium text-ink">
                          Six-month-eligible examples
                        </td>
                        <td className="px-3 py-3">
                          <CohortBadge tone="green">Prod.</CohortBadge>
                        </td>
                        <td className="px-3 py-3 text-right font-mono font-semibold text-steam-green tabular-nums">
                          {formatInt(eligibility?.eligible_training_examples)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono text-ink tabular-nums">
                          {formatInt(eligibility?.unique_training_games)}
                        </td>
                        <td className="px-4 py-3">
                          Inputs with ≥ 6 consecutive months ending at month t
                          used for forecasting splits.
                        </td>
                      </tr>
                      <tr className="hover:bg-raised/40">
                        <td className="px-4 py-3 font-medium text-ink">
                          Dataset 1 — Store metadata snapshot
                        </td>
                        <td className="px-3 py-3">
                          <CohortBadge tone="purple">Catalog</CohortBadge>
                        </td>
                        <td className="px-3 py-3 text-right font-mono font-semibold text-ink tabular-nums">
                          {formatInt(datasetStats?.dataset1_unique_games)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono text-ink tabular-nums">
                          125,854
                        </td>
                        <td className="px-4 py-3">
                          Supplementary present-day metadata (1 blank-name row
                          excluded from Game Comparison catalog).
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </Panel>
            ) : (
              <UnavailablePanel
                title="Dataset sources & cohort definitions"
                detail="Cohort counts across raw, paired, and eligible data."
                message="Dataset cohort summary is currently unavailable."
              />
            )}

            {datasetStats || eligibility ? (
              <Panel className="p-5">
                <PanelTitle
                  title="Data integrity & catalog matching checks"
                  detail="Validation checks confirming key uniqueness, valid month parsing, and metadata join coverage."
                />
                <div className="mt-4 overflow-x-auto rounded-lg border border-line bg-canvas/45">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-line bg-rail text-[0.66rem] font-semibold tracking-[0.1em] text-faint uppercase">
                        <th className="px-4 py-2.5">Check</th>
                        <th className="px-3 py-2.5">Status</th>
                        <th className="px-3 py-2.5 text-right">Value</th>
                        <th className="px-4 py-2.5">Note</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line/60 text-muted">
                      <tr className="hover:bg-raised/40">
                        <td className="px-4 py-2.5 text-ink">
                          Duplicate (AppID, month) groups
                        </td>
                        <td className="px-3 py-2.5">
                          <CohortBadge
                            tone={
                              (eligibility?.duplicate_appid_month_groups ?? 0) === 0
                                ? "green"
                                : "orange"
                            }
                          >
                            {(eligibility?.duplicate_appid_month_groups ?? 0) === 0
                              ? "Pass"
                              : "Check"}
                          </CohortBadge>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-ink tabular-nums">
                          {formatInt(eligibility?.duplicate_appid_month_groups)}
                        </td>
                        <td className="px-4 py-2.5">
                          Ambiguous keys excluded rather than silently averaged.
                        </td>
                      </tr>
                      <tr className="hover:bg-raised/40">
                        <td className="px-4 py-2.5 text-ink">
                          Invalid AppID / month rows
                        </td>
                        <td className="px-3 py-2.5">
                          <CohortBadge
                            tone={
                              (eligibility?.invalid_monthly_appid_rows ?? 0) === 0 &&
                              (eligibility?.invalid_month_rows ?? 0) === 0
                                ? "green"
                                : "orange"
                            }
                          >
                            {(eligibility?.invalid_monthly_appid_rows ?? 0) === 0 &&
                            (eligibility?.invalid_month_rows ?? 0) === 0
                              ? "Pass"
                              : "Check"}
                          </CohortBadge>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-ink tabular-nums">
                          {formatInt(eligibility?.invalid_monthly_appid_rows)} /{" "}
                          {formatInt(eligibility?.invalid_month_rows)}
                        </td>
                        <td className="px-4 py-2.5">
                          Raw Dataset 2 validation checks.
                        </td>
                      </tr>
                      <tr className="hover:bg-raised/40">
                        <td className="px-4 py-2.5 text-ink">
                          Dataset 2 → Dataset 1 match
                        </td>
                        <td className="px-3 py-2.5">
                          <CohortBadge tone="cyan">94.69%</CohortBadge>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-ink tabular-nums">
                          {formatInt(
                            eligibility?.metadata_matched_games ??
                              datasetStats?.monthly_games_matching_dataset1,
                          )}{" "}
                          /{" "}
                          {formatInt(
                            eligibility?.games_without_metadata_match ??
                              datasetStats?.monthly_games_without_dataset1_match,
                          )}
                        </td>
                        <td className="px-4 py-2.5">
                          Matched / unmatched (of{" "}
                          {formatInt(datasetStats?.raw_monthly_distinct_games)}{" "}
                          Dataset 2 games). Unmatched games remain in
                          forecasting; 30 matched games are pre-launch-only.
                        </td>
                      </tr>
                      <tr className="hover:bg-raised/40">
                        <td className="px-4 py-2.5 text-ink">
                          Genuine zero target rows
                        </td>
                        <td className="px-3 py-2.5">
                          <CohortBadge tone="blue">Retained</CohortBadge>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-ink tabular-nums">
                          {formatInt(datasetStats?.genuine_zero_target_rows)} /{" "}
                          {formatInt(eligibility?.genuine_zero_targets)}
                        </td>
                        <td className="px-4 py-2.5">
                          Retained in adjacent pairs / six-month-eligible
                          examples.
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </Panel>
            ) : (
              <UnavailablePanel
                title="Data integrity & catalog matching checks"
                detail="Key uniqueness and join coverage metrics."
                message="Integrity summary is currently unavailable."
              />
            )}
          </>
        ) : null}

        {view === "preprocessing" ? (
          <>
            {(data?.row_retention ?? []).length > 0 || eligibility ? (
              <Panel className="border-t-2 border-t-steam-cyan p-5">
                <PanelTitle
                  title="Row retention & exclusion summary"
                  detail="Missing months remain unobserved (never zero-filled). Pair retention scenarios reflect the 590,531 adjacent-month pairs cohort."
                  action={
                    <div className="flex items-center gap-1.5">
                      <CohortBadge tone="green">Retained</CohortBadge>
                      <CohortBadge tone="orange">Excluded</CohortBadge>
                    </div>
                  }
                />
                <div className="mt-4 overflow-x-auto rounded-lg border border-line bg-canvas/45">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-line bg-rail text-[0.66rem] font-semibold tracking-[0.1em] text-faint uppercase">
                        <th className="px-4 py-2.5">Scenario / exclusion</th>
                        <th className="px-3 py-2.5">Disposition</th>
                        <th className="px-3 py-2.5 text-right">Rows</th>
                        <th className="px-4 py-2.5 text-right">Share / scope</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line/60 text-muted">
                      {(data?.row_retention ?? []).map((item) => (
                        <tr
                          key={item.scenario}
                          className="border-l-2 border-l-steam-green/80 hover:bg-raised/40"
                        >
                          <td className="px-4 py-2.5 font-medium text-ink">
                            {item.scenario}
                          </td>
                          <td className="px-3 py-2.5">
                            <CohortBadge tone="green">Retained</CohortBadge>
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono font-semibold text-steam-green tabular-nums">
                            {formatInt(item.rows_available)}
                          </td>
                          <td className="px-4 py-2.5 text-right font-mono text-ink tabular-nums">
                            {formatPercent(item.percent_of_dataset)} of pairs
                          </td>
                        </tr>
                      ))}
                      {eligibility ? (
                        <>
                          <tr className="border-l-2 border-l-steam-orange/80 hover:bg-raised/40">
                            <td className="px-4 py-2.5 text-ink">
                              Inputs below 6 consecutive months
                            </td>
                            <td className="px-3 py-2.5">
                              <CohortBadge tone="orange">Excluded</CohortBadge>
                            </td>
                            <td className="px-3 py-2.5 text-right font-mono text-steam-orange tabular-nums">
                              {formatInt(eligibility.inputs_below_min_history)}
                            </td>
                            <td className="px-4 py-2.5 text-right text-faint">
                              All raw rows
                            </td>
                          </tr>
                          <tr className="border-l-2 border-l-steam-orange/80 hover:bg-raised/40">
                            <td className="px-4 py-2.5 text-ink">
                              Internal missing next-month gaps (≥ 6m history)
                            </td>
                            <td className="px-3 py-2.5">
                              <CohortBadge tone="orange">Excluded</CohortBadge>
                            </td>
                            <td className="px-3 py-2.5 text-right font-mono text-steam-orange tabular-nums">
                              {formatInt(
                                eligibility.internal_missing_next_month_gaps,
                              )}
                            </td>
                            <td className="px-4 py-2.5 text-right text-faint">
                              ≥ 6m inputs
                            </td>
                          </tr>
                          <tr className="border-l-2 border-l-steam-orange/80 hover:bg-raised/40">
                            <td className="px-4 py-2.5 text-ink">
                              Terminal rows without next month (≥ 6m history)
                            </td>
                            <td className="px-3 py-2.5">
                              <CohortBadge tone="orange">Excluded</CohortBadge>
                            </td>
                            <td className="px-3 py-2.5 text-right font-mono text-steam-orange tabular-nums">
                              {formatInt(
                                eligibility.terminal_observations_without_next_month,
                              )}
                            </td>
                            <td className="px-4 py-2.5 text-right text-faint">
                              ≥ 6m inputs
                            </td>
                          </tr>
                        </>
                      ) : null}
                    </tbody>
                  </table>
                </div>
              </Panel>
            ) : (
              <UnavailablePanel
                title="Row retention & exclusion summary"
                detail="Row retention scenarios and gap counts."
                message="Row retention summary is currently unavailable."
              />
            )}

            {(data?.missingness ?? []).length > 0 ? (
              <Panel className="p-5">
                <PanelTitle
                  title="Feature missingness audit (590,531 adjacent pairs)"
                  detail="Missing counts reflect unavailable preceding observations or unmatched Dataset 1 metadata — never converted to zero."
                  action={
                    <StatusLabel>
                      {(data?.missingness ?? []).length} columns
                    </StatusLabel>
                  }
                />
                <div className="mt-4 max-h-96 overflow-auto rounded-lg border border-line bg-canvas/45">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="sticky top-0 z-10 bg-rail">
                      <tr className="border-b border-line text-[0.66rem] font-semibold tracking-[0.1em] text-faint uppercase">
                        <th className="px-4 py-2.5">Column</th>
                        <th className="px-3 py-2.5">Dtype</th>
                        <th className="px-3 py-2.5 text-right">Missing rows</th>
                        <th className="px-4 py-2.5 text-right">Missing %</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line/60 text-muted">
                      {(data?.missingness ?? []).map((item) => {
                        const pct = Math.max(
                          0,
                          Math.min(100, item.missing_percent),
                        );
                        const barClass =
                          pct === 0
                            ? "bg-steam-green/50"
                            : pct >= 5
                              ? "bg-steam-orange"
                              : "bg-steam-cyan";
                        return (
                          <tr key={item.feature} className="hover:bg-raised/40">
                            <td className="px-4 py-2 font-mono text-[0.72rem] text-ink">
                              {item.feature}
                            </td>
                            <td className="px-3 py-2 font-mono text-[0.7rem]">
                              {item.dtype}
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums">
                              {formatInt(item.missing_count)}
                            </td>
                            <td className="px-4 py-2">
                              <div className="flex items-center justify-end gap-2.5">
                                <div
                                  className="hidden h-1.5 w-20 overflow-hidden rounded-sm bg-raised sm:block"
                                  aria-hidden="true"
                                >
                                  <div
                                    className={`h-full rounded-sm ${barClass}`}
                                    style={{
                                      width: `${pct === 0 ? 0 : Math.max(pct, 2)}%`,
                                    }}
                                  />
                                </div>
                                <span
                                  className={`w-12 text-right font-mono tabular-nums ${
                                    pct >= 5
                                      ? "text-steam-orange"
                                      : pct === 0
                                        ? "text-steam-green"
                                        : "text-ink"
                                  }`}
                                >
                                  {formatPercent(item.missing_percent)}
                                </span>
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </Panel>
            ) : (
              <UnavailablePanel
                title="Feature missingness audit"
                detail="Missing counts across columns."
                message="Missingness summary is currently unavailable."
              />
            )}
          </>
        ) : null}

        {view === "eda" ? (
          <>
            <Panel className="border-t-2 border-t-steam-green p-5">
              <PanelTitle
                title="Target CCU distribution (590,531 adjacent pairs)"
                detail="Right-skewed monthly average CCU quantiles on a log10(1 + CCU) scale, alongside training-only Low, Medium, and High input-CCU tertiles."
                action={
                  distribution ? (
                    <StatusLabel>
                      {formatInt(distribution.count)} pairs
                    </StatusLabel>
                  ) : undefined
                }
              />
              <CcuDistributionChart
                distribution={distribution}
                groups={data?.ccu_groups ?? []}
              />
            </Panel>

            <Panel className="p-5">
              <PanelTitle
                title="Calendar-month seasonal profile"
                detail="Descriptive Jan–Dec averages computed across observed calendar years. Reflects historical platform mix alongside seasonal activity."
              />
              <CalendarSeasonalityChart
                seasonality={data?.calendar_seasonality ?? []}
              />
            </Panel>
          </>
        ) : null}

        {view === "features" ? (
          <>
            <Panel className="border-t-2 border-t-steam-purple p-5">
              <PanelTitle
                title="Production feature set"
                detail={
                  productionModel
                    ? `${productionModel.feature_configuration} · ${productionModel.feature_count} past-only features used in the deployed model. Game age and static Dataset 1 metadata are excluded.`
                    : "Production model feature metadata."
                }
                action={
                  productionModel ? (
                    <StatusLabel>
                      {productionModel.feature_count} features
                    </StatusLabel>
                  ) : undefined
                }
              />
              {groupedProductionFeatures.length > 0 ? (
                <div className="mt-4 grid gap-3 md:grid-cols-3">
                  {groupedProductionFeatures.map((group) => (
                    <div
                      key={group.label}
                      className={`rounded-lg border border-line border-t-2 bg-canvas/45 p-3.5 ${group.border}`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <p className="flex items-center gap-1.5 font-mono text-[0.66rem] font-semibold tracking-[0.08em] text-muted uppercase">
                          <span
                            className={`size-1.5 rounded-full ${group.dot}`}
                          />
                          {group.label}
                        </p>
                        <span className="font-mono text-[0.65rem] text-faint tabular-nums">
                          {group.columns.length}
                        </span>
                      </div>
                      <div className="mt-3 flex flex-col gap-1.5">
                        {group.columns.map((column) => (
                          <span
                            key={column}
                            className={`rounded-md border px-2 py-1 font-mono text-[0.72rem] break-all ${group.tone}`}
                          >
                            {column}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="mt-4 rounded-lg border border-dashed border-line bg-canvas/45 px-4 py-6 text-sm text-muted">
                  Production feature metadata is currently unavailable.
                </p>
              )}
              <p className="mt-3 text-xs text-faint">
                Note:{" "}
                <span className="font-mono text-muted">game_age_months</span>{" "}
                contains negative and missing listed-release values and is not
                used as a production feature.
              </p>
            </Panel>

            {reliableCorrelations.length > 0 ? (
              <Panel className="p-5">
                <PanelTitle
                  title="Target correlation diagnostics (not feature importance)"
                  detail="Descriptive Pearson and Spearman correlations with next-month target CCU from training rows of the 590,531 adjacent-month pairs cohort. Correlation does not measure feature importance or causation."
                  action={<CohortBadge tone="cyan">Diagnostic only</CohortBadge>}
                />
                <div className="mt-4 max-h-96 overflow-auto rounded-lg border border-line bg-canvas/45">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="sticky top-0 z-10 bg-rail">
                      <tr className="border-b border-line text-[0.66rem] font-semibold tracking-[0.1em] text-faint uppercase">
                        <th className="px-4 py-2.5">Feature</th>
                        <th className="px-3 py-2.5 text-right">Pearson r</th>
                        <th className="px-3 py-2.5 text-right">Spearman rho</th>
                        <th className="px-3 py-2.5 text-right">Pairs</th>
                        <th className="px-4 py-2.5">Split</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line/60 text-muted">
                      {reliableCorrelations.map((item) => (
                        <tr
                          key={`${item.feature}-${item.analysis_split}`}
                          className="hover:bg-raised/40"
                        >
                          <td className="px-4 py-2 font-mono text-[0.72rem] text-ink">
                            {item.feature}
                          </td>
                          <td className="px-3 py-2">
                            <div className="flex items-center justify-end gap-2">
                              <CorrelationBar value={item.pearson_with_target} />
                              <span className="w-12 text-right font-mono tabular-nums">
                                {formatDecimal(item.pearson_with_target, 3)}
                              </span>
                            </div>
                          </td>
                          <td className="px-3 py-2">
                            <div className="flex items-center justify-end gap-2">
                              <CorrelationBar
                                value={item.spearman_with_target}
                              />
                              <span className="w-12 text-right font-mono text-ink tabular-nums">
                                {formatDecimal(item.spearman_with_target, 3)}
                              </span>
                            </div>
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {formatInt(item.pair_count)}
                          </td>
                          <td className="px-4 py-2 text-faint">
                            {item.analysis_split}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {hasGameAgeCorrelation ? (
                  <p className="mt-3 text-xs text-faint">
                    <span className="font-mono text-muted">
                      game_age_months
                    </span>{" "}
                    is omitted from this table because listed-date anomalies
                    make it unreliable as a forecasting feature.
                  </p>
                ) : null}
              </Panel>
            ) : (
              <UnavailablePanel
                title="Target correlation diagnostics"
                detail="Descriptive Pearson and Spearman correlations."
                message="Correlation rows are currently unavailable."
              />
            )}
          </>
        ) : null}

        {view === "preparation" ? (
          <>
            <Panel className="border-t-2 border-t-steam-orange p-5">
              <PanelTitle
                title="Six-month-eligible chronological splits"
                detail="Time-ordered target-month splits backing the production model (training + validation = 496,360 rows; test = 42,375 rows held out)."
              />
              <ChronologicalSplitsChart
                splits={data?.chronological_splits ?? []}
                loading={loading}
              />
            </Panel>

            <Panel className="p-5">
              <PanelTitle
                title="Cohort split comparison"
                detail="Avoid confusing the pre-filter EDA pair cohort with the six-month-eligible production split."
                action={<StatusLabel>2 distinct cohorts</StatusLabel>}
              />
              <div className="mt-4 overflow-x-auto rounded-lg border border-line bg-canvas/45">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-line bg-rail text-[0.66rem] font-semibold tracking-[0.1em] text-faint uppercase">
                      <th className="px-4 py-2.5">Split</th>
                      <th className="px-3 py-2.5">Target window</th>
                      <th className="px-3 py-2.5 text-right">
                        Pair cohort (EDA)
                      </th>
                      <th className="px-3 py-2.5 text-right">
                        Eligible cohort (prod.)
                      </th>
                      <th className="px-4 py-2.5 text-right">Difference</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line/60 text-muted">
                    <tr className="hover:bg-raised/40">
                      <td className="px-4 py-2.5 font-medium text-ink">
                        <span className="inline-flex items-center gap-2">
                          <span className="size-2 rounded-xs bg-steam-blue" />
                          Training
                        </span>
                      </td>
                      <td className="px-3 py-2.5 font-mono">Through 2023-09</td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                        497,664
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono font-semibold text-steam-green tabular-nums">
                        451,062
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-steam-orange tabular-nums">
                        −46,602
                      </td>
                    </tr>
                    <tr className="hover:bg-raised/40">
                      <td className="px-4 py-2.5 font-medium text-ink">
                        <span className="inline-flex items-center gap-2">
                          <span className="size-2 rounded-xs bg-steam-green" />
                          Validation
                        </span>
                      </td>
                      <td className="px-3 py-2.5 font-mono">
                        2023-10 – 2024-09
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                        47,743
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono font-semibold text-steam-green tabular-nums">
                        45,298
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-steam-orange tabular-nums">
                        −2,445
                      </td>
                    </tr>
                    <tr className="hover:bg-raised/40">
                      <td className="px-4 py-2.5 font-medium text-ink">
                        <span className="inline-flex items-center gap-2">
                          <span className="size-2 rounded-xs bg-steam-orange" />
                          Test (held out)
                        </span>
                      </td>
                      <td className="px-3 py-2.5 font-mono">
                        2024-10 – 2025-09
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                        45,124
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono font-semibold text-ink tabular-nums">
                        42,375
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-steam-orange tabular-nums">
                        −2,749
                      </td>
                    </tr>
                    <tr className="border-t border-line bg-rail/60 font-semibold text-ink">
                      <td className="px-4 py-2.5">Total</td>
                      <td className="px-3 py-2.5 font-mono">
                        158 target months
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                        590,531
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                        538,735
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-steam-orange tabular-nums">
                        −51,796
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p className="mt-3 rounded-r-md border border-line border-l-2 border-l-steam-blue bg-raised/40 px-3.5 py-2.5 text-xs leading-relaxed text-faint">
                Note: The pair-cohort counts (497,664 / 47,743 / 45,124) are
                verified from the pre-filter EDA split summary; the eligible
                counts (451,062 / 45,298 / 42,375) come from{" "}
                <span className="font-mono text-muted">
                  /api/analysis.chronological_splits
                </span>
                . Production weights fit training + validation (496,360 rows)
                and exclude the held-out test split.
              </p>
            </Panel>
          </>
        ) : null}

        {view === "evaluation" ? (
          <>
            <Panel className="border-t-2 border-t-steam-blue p-5">
              <PanelTitle
                title="Monthly actual vs predicted CCU"
                detail="Experimental price_f2p baseline — metadata-matched test subset (40,633 of 42,375 rows). Not the deployed production model."
                action={
                  comparison ? (
                    <div className="flex items-center gap-1.5">
                      <CohortBadge tone="orange">Experimental</CohortBadge>
                      <StatusLabel>
                        {formatInt(comparison.total_observations)} test rows
                      </StatusLabel>
                    </div>
                  ) : undefined
                }
              />
              <ActualVsPredictedChart comparison={comparison} />
            </Panel>

            <Panel className="p-5">
              <PanelTitle
                title="Residual distribution (predicted − actual)"
                detail="Experimental price_f2p baseline — metadata-matched test subset (40,633 of 42,375 rows)."
              />
              <ResidualBucketsChart comparison={comparison} />
            </Panel>
          </>
        ) : null}
      </div>
    </div>
  );
}
