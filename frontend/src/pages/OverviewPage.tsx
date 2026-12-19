import { useEffect, useState } from "react";
import {
  ChronologicalSplitsChart,
  MonthlyActivityChart,
} from "../components/OverviewCharts";
import { Button, PageHeader, Panel, PanelTitle } from "../components/ui";
import {
  API,
  ApiError,
  checkApiHealth,
  fetchOverview,
  type OverviewResponse,
} from "../lib/api";

type HealthState =
  | { status: "loading" }
  | { status: "connected"; apiStatus: string }
  | { status: "unavailable"; message: string };

type OverviewState =
  | { status: "loading" }
  | { status: "loaded"; data: OverviewResponse }
  | { status: "error"; message: string };

const INTEGER_FORMATTER = new Intl.NumberFormat("en");
const DECIMAL_FORMATTER = new Intl.NumberFormat("en", {
  maximumFractionDigits: 2,
});

function formatInt(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return "Unavailable";
  }
  return INTEGER_FORMATTER.format(value);
}

function formatDec(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return "Unavailable";
  }
  return DECIMAL_FORMATTER.format(value);
}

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

type KpiAccent = "blue" | "green" | "cyan" | "orange";

const KPI_ACCENTS: Record<
  KpiAccent,
  { border: string; value: string; dot: string; badge: string }
> = {
  blue: {
    border: "border-t-steam-blue",
    value: "text-steam-blue",
    dot: "bg-steam-blue",
    badge: "border-steam-blue/30 bg-steam-blue/10 text-steam-blue",
  },
  green: {
    border: "border-t-steam-green",
    value: "text-steam-green",
    dot: "bg-steam-green",
    badge: "border-steam-green/30 bg-steam-green/10 text-steam-green",
  },
  cyan: {
    border: "border-t-steam-cyan",
    value: "text-ink",
    dot: "bg-steam-cyan",
    badge: "border-steam-cyan/30 bg-steam-cyan/10 text-steam-cyan",
  },
  orange: {
    border: "border-t-steam-orange",
    value: "text-steam-orange",
    dot: "bg-steam-orange",
    badge: "border-steam-orange/30 bg-steam-orange/10 text-steam-orange",
  },
};

function StatCard({
  label,
  value,
  detail,
  accent,
  badge,
  status,
  compactValue = false,
}: {
  label: string;
  value: string;
  detail: string;
  accent: KpiAccent;
  badge?: string;
  status: "loading" | "ready" | "unavailable";
  compactValue?: boolean;
}) {
  const styles = KPI_ACCENTS[accent];

  return (
    <article
      className={`panel flex flex-col border-t-2 px-4 py-4 sm:px-5 ${styles.border}`}
    >
      <div className="flex items-center justify-between gap-2">
        <h3 className="flex items-center gap-1.5 font-mono text-[0.68rem] font-semibold tracking-[0.1em] text-faint uppercase">
          <span className={`size-1.5 rounded-full ${styles.dot}`} />
          {label}
        </h3>
        {status === "loading" ? (
          <span className="font-mono text-[0.64rem] text-steam-blue uppercase">
            Loading
          </span>
        ) : status === "unavailable" ? (
          <span className="font-mono text-[0.64rem] text-steam-orange uppercase">
            Unavailable
          </span>
        ) : badge ? (
          <span
            className={`rounded border px-1.5 py-0.5 font-mono text-[0.65rem] font-semibold tabular-nums ${styles.badge}`}
          >
            {badge}
          </span>
        ) : null}
      </div>
      <p
        className={`mt-3 font-display leading-tight font-bold tracking-tight tabular-nums ${
          compactValue ? "text-[1.4rem] sm:text-[1.5rem]" : "text-[1.85rem] sm:text-[2rem]"
        } ${styles.value}`}
      >
        {value}
      </p>
      <p className="mt-2 text-xs leading-relaxed text-muted">{detail}</p>
    </article>
  );
}

type FeatureGroupSpec = {
  label: string;
  tone: string;
  dot: string;
  border: string;
  match: (column: string) => boolean;
};

const FEATURE_GROUPS: ReadonlyArray<FeatureGroupSpec> = [
  {
    label: "Level & lag",
    tone: "border-steam-cyan/30 bg-steam-cyan/10 text-steam-cyan",
    dot: "bg-steam-cyan",
    border: "border-t-steam-cyan/70",
    match: (col) => col === "input_avg_players" || col === "lag_1_avg_players",
  },
  {
    label: "Momentum & rolling",
    tone: "border-steam-green/30 bg-steam-green/10 text-steam-green",
    dot: "bg-steam-green",
    border: "border-t-steam-green/70",
    match: (col) =>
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
    match: (col) => col.includes("month_sin") || col.includes("month_cos"),
  },
];

const FUNNEL_STEPS = [
  {
    step: "01",
    stage: "Raw Dataset 2 observations",
    count: "612,265",
    share: 100,
    delta: null,
    note: "6,729 valid Steam AppIDs from July 2012 to September 2025 (0 invalid IDs, months, or averages).",
    color: "#66c0f4",
  },
  {
    step: "02",
    stage: "Adjacent monthly pairs (t → t+1)",
    count: "590,531",
    share: 96.45,
    delta: "−21,734 gaps & terminal rows",
    note: "6,649 games. Excludes 15,005 internal missing next-month gaps and 6,729 terminal rows. Retains 686 genuine zero targets.",
    color: "#38bdf8",
  },
  {
    step: "03",
    stage: "Six-month eligible forecasting examples",
    count: "538,735",
    share: 87.99,
    delta: "−51,796 short-history pairs",
    note: "6,317 games with ≥ 6 consecutive months through month t. 51,796 paired examples have insufficient consecutive history. Retains 250 genuine zero targets.",
    color: "#57c98a",
  },
] as const;

const JACCARD_WEIGHTS = [
  { label: "tags 50%", width: 50, color: "#66c0f4", textClass: "text-steam-blue" },
  { label: "genres 30%", width: 30, color: "#e59348", textClass: "text-steam-orange" },
  { label: "categories 20%", width: 20, color: "#a78bfa", textClass: "text-steam-purple" },
] as const;

const LIVE_ENDPOINTS = [
  { method: "GET", path: API.health, purpose: "Backend health check" },
  { method: "GET", path: API.overview, purpose: "Overview metrics & model metadata" },
  { method: "GET", path: API.analysis, purpose: "Data analysis & experiment artifacts" },
  { method: "POST", path: API.predict, purpose: "One-month-ahead CCU forecast" },
  {
    method: "GET",
    path: API.gameMetadataOptions,
    purpose: "Catalog genres, categories & tags",
  },
  {
    method: "POST",
    path: API.profileRecommendations,
    purpose: "Similar Game Comparison (top 5)",
  },
  { method: "GET", path: API.gameSearch, purpose: "Legacy title lookup" },
  {
    method: "GET",
    path: "http://localhost:8000/api/games/{app_id}/recommendations",
    purpose: "Legacy AppID lookup",
  },
] as const;

export function OverviewPage() {
  const [health, setHealth] = useState<HealthState>({ status: "loading" });
  const [healthCheckCount, setHealthCheckCount] = useState(0);

  const [overviewState, setOverviewState] = useState<OverviewState>({
    status: "loading",
  });
  const [overviewReloadCount, setOverviewReloadCount] = useState(0);

  useEffect(() => {
    const controller = new AbortController();

    async function loadHealth() {
      setHealth({ status: "loading" });
      try {
        const result = await checkApiHealth(controller.signal);
        if (controller.signal.aborted) {
          return;
        }
        if (result.status.trim().toLowerCase() === "ok") {
          setHealth({ status: "connected", apiStatus: result.status });
        } else {
          setHealth({
            status: "unavailable",
            message: `Health endpoint returned status "${result.status}".`,
          });
        }
      } catch (error) {
        if (
          controller.signal.aborted ||
          (error instanceof DOMException && error.name === "AbortError")
        ) {
          return;
        }
        const message =
          error instanceof ApiError || error instanceof Error
            ? error.message
            : "Unable to reach the FastAPI health endpoint.";
        setHealth({ status: "unavailable", message });
      }
    }

    void loadHealth();

    return () => {
      controller.abort();
    };
  }, [healthCheckCount]);

  useEffect(() => {
    const controller = new AbortController();

    async function loadOverview() {
      setOverviewState({ status: "loading" });
      try {
        const data = await fetchOverview(controller.signal);
        if (controller.signal.aborted) {
          return;
        }
        setOverviewState({ status: "loaded", data });
      } catch (error) {
        if (
          controller.signal.aborted ||
          (error instanceof DOMException && error.name === "AbortError")
        ) {
          return;
        }
        const message =
          error instanceof ApiError || error instanceof Error
            ? error.message
            : "Unable to load project overview statistics.";
        setOverviewState({ status: "error", message });
      }
    }

    void loadOverview();

    return () => {
      controller.abort();
    };
  }, [overviewReloadCount]);

  const overview =
    overviewState.status === "loaded" ? overviewState.data : null;
  const stats = overview?.dataset_statistics ?? null;
  const dist = overview?.ccu_distribution ?? null;
  const model = overview?.production_model ?? null;
  const splits = overview?.chronological_splits ?? [];
  const activity = overview?.monthly_activity ?? [];

  const isLoadingOverview = overviewState.status === "loading";
  const datasetStatus = isLoadingOverview
    ? "loading"
    : stats
      ? "ready"
      : "unavailable";

  const splitRowTotal = splits.reduce((sum, item) => sum + item.row_count, 0);
  const featureColumns = model?.feature_columns ?? [];

  const groupedFeatures = FEATURE_GROUPS.map((group) => ({
    ...group,
    columns: featureColumns.filter(group.match),
  })).filter((group) => group.columns.length > 0);
  const otherFeatures = featureColumns.filter(
    (col) => !FEATURE_GROUPS.some((group) => group.match(col)),
  );
  if (otherFeatures.length > 0) {
    groupedFeatures.push({
      label: "Other features",
      tone: "border-line bg-raised/60 text-muted",
      dot: "bg-faint",
      border: "border-t-line",
      match: () => true,
      columns: otherFeatures,
    });
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-line pb-5">
        <div className="min-w-0 flex-1 [&>header]:mb-0">
          <PageHeader
            kicker="Administrator"
            title="Overview"
            lede="Operational snapshot of Steam Game Launch Advisor's two live capabilities, verified dataset coverage, forecasting funnel, production model features, and FastAPI routes."
          />
        </div>
        <div className="flex shrink-0 items-center gap-2 rounded-lg border border-line bg-panel px-2.5 py-2">
          <StatusPill
            tone={
              health.status === "loading"
                ? "loading"
                : health.status === "connected"
                  ? "connected"
                  : "unavailable"
            }
          >
            {health.status === "loading"
              ? "Checking API"
              : health.status === "connected"
                ? "API connected"
                : "API unavailable"}
          </StatusPill>
          <Button
            variant="secondary"
            disabled={health.status === "loading"}
            onClick={() => setHealthCheckCount((count) => count + 1)}
          >
            {health.status === "loading" ? "Checking..." : "Recheck"}
          </Button>
        </div>
      </div>

      {overviewState.status === "error" ? (
        <div
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3.5 text-sm"
          role="alert"
        >
          <div>
            <p className="font-semibold text-steam-orange">
              Overview statistics unavailable
            </p>
            <p className="mt-1 text-ink">{overviewState.message}</p>
          </div>
          <Button
            variant="secondary"
            onClick={() => setOverviewReloadCount((count) => count + 1)}
          >
            Retry overview
          </Button>
        </div>
      ) : null}

      {overview && overview.warnings.length > 0 ? (
        <div
          className="rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3.5 text-sm"
          role="status"
          aria-live="polite"
        >
          <p className="font-semibold text-steam-orange">Overview data notices</p>
          <ul className="mt-1.5 list-disc space-y-1 pl-5 text-ink">
            {overview.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      ) : null}

      <section
        aria-labelledby="capabilities-heading"
        className="grid gap-4 lg:grid-cols-2"
      >
        <h2 id="capabilities-heading" className="sr-only">
          Active capabilities
        </h2>

        <Panel className="flex flex-col border-t-2 border-t-steam-green p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[0.65rem] font-semibold tracking-[0.12em] text-steam-green uppercase">
                Capability 01 · Regression
              </p>
              <h3 className="mt-1 font-display text-lg font-bold tracking-tight text-ink">
                Next-Month CCU Forecasting
              </h3>
            </div>
            <StatusPill tone="connected">Live model</StatusPill>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-muted">
            Predicts average concurrent players strictly one calendar month
            ahead using only past-only monthly CCU history.
          </p>
          <dl className="mt-4 divide-y divide-line/70 border-t border-line/70 text-xs leading-relaxed">
            <div className="grid gap-1 py-2.5 sm:grid-cols-[128px_1fr] sm:gap-3">
              <dt className="font-mono text-[0.68rem] font-semibold text-faint uppercase">
                Input
              </dt>
              <dd className="text-muted">
                6 consecutive monthly observations ending in the current cycle.
                No Steam AppID, price, release date, or tags needed.
              </dd>
            </div>
            <div className="grid gap-1 py-2.5 sm:grid-cols-[128px_1fr] sm:gap-3">
              <dt className="font-mono text-[0.68rem] font-semibold text-faint uppercase">
                Model &amp; target
              </dt>
              <dd className="text-muted">
                {model
                  ? `${model.model_name} (${model.feature_configuration}, ${model.feature_count} features, ${model.target_transformation} target inverted to CCU and zero-clipped).`
                  : isLoadingOverview
                    ? "Loading production model metadata..."
                    : "Metadata unavailable."}
              </dd>
            </div>
            <div className="grid gap-1 pt-2.5 sm:grid-cols-[128px_1fr] sm:gap-3">
              <dt className="font-mono text-[0.68rem] font-semibold text-faint uppercase">
                Integrity rules
              </dt>
              <dd className="text-muted">
                Missing months are never zero-filled; genuine zero CCU
                observations are retained.
              </dd>
            </div>
          </dl>
        </Panel>

        <Panel className="flex flex-col border-t-2 border-t-steam-orange p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[0.65rem] font-semibold tracking-[0.12em] text-steam-orange uppercase">
                Capability 02 · Retrieval
              </p>
              <h3 className="mt-1 font-display text-lg font-bold tracking-tight text-ink">
                Similar Game Comparison
              </h3>
            </div>
            <StatusPill tone="connected">Live catalog</StatusPill>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-muted">
            Compares a launched game&apos;s profile and post-launch CCU
            trajectory against the 5 closest Steam catalog peers aligned by
            months since launch (M+0, M+1, ...).
          </p>

          <div className="mt-4 rounded-lg border border-line bg-canvas/55 p-3">
            <div className="mb-2 flex items-center justify-between gap-2 text-[0.68rem]">
              <span className="font-mono font-semibold text-faint uppercase">
                Weighted Jaccard similarity
              </span>
              <span className="text-faint">Never ranked by popularity</span>
            </div>
            <div
              className="flex h-2.5 w-full overflow-hidden rounded-sm bg-canvas"
              role="img"
              aria-label="Weighted Jaccard weights: tags 50%, genres 30%, categories 20%"
            >
              {JACCARD_WEIGHTS.map((weight, index) => (
                <div
                  key={weight.label}
                  style={{
                    width: `${weight.width}%`,
                    backgroundColor: weight.color,
                  }}
                  className={index > 0 ? "border-l border-canvas" : ""}
                />
              ))}
            </div>
            <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[0.7rem]">
              {JACCARD_WEIGHTS.map((weight) => (
                <span key={weight.label} className="inline-flex items-center gap-1.5">
                  <span
                    className="size-2 rounded-xs"
                    style={{ backgroundColor: weight.color }}
                  />
                  <span className={weight.textClass}>{weight.label}</span>
                </span>
              ))}
            </div>
          </div>

          <dl className="mt-3 divide-y divide-line/70 text-xs leading-relaxed">
            <div className="grid gap-1 py-2 sm:grid-cols-[128px_1fr] sm:gap-3">
              <dt className="font-mono text-[0.68rem] font-semibold text-faint uppercase">
                Eligible pool
              </dt>
              <dd className="text-muted">
                <span className="font-mono text-ink tabular-nums">6,342</span>{" "}
                games with ≥ 1 usable post-launch CCU month out of{" "}
                <span className="font-mono text-ink tabular-nums">125,854</span>{" "}
                named catalog titles (125,855 raw Dataset 1 AppIDs; AppID 396420
                has a blank name).
              </dd>
            </div>
            <div className="grid gap-1 pt-2 sm:grid-cols-[128px_1fr] sm:gap-3">
              <dt className="font-mono text-[0.68rem] font-semibold text-faint uppercase">
                Dataset split
              </dt>
              <dd className="text-muted">
                <span className="font-mono text-ink tabular-nums">6,372</span>{" "}
                Dataset 2 games match Dataset 1, including{" "}
                <span className="font-mono text-ink tabular-nums">30</span>{" "}
                pre-launch-only games excluded from Game Comparison.
              </dd>
            </div>
          </dl>
        </Panel>
      </section>

      <section aria-labelledby="dataset-stats">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2
            id="dataset-stats"
            className="font-display text-base font-bold tracking-tight text-ink"
          >
            Verified dataset overview
          </h2>
          <span className="font-mono text-[0.7rem] text-faint">
            Authoritative source counts · no imputed values
          </span>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <StatCard
            label="Raw Dataset 2"
            accent="blue"
            status={datasetStatus}
            value={
              isLoadingOverview
                ? "…"
                : stats?.raw_monthly_observations != null
                  ? formatInt(stats.raw_monthly_observations)
                  : "612,265"
            }
            detail={`Observations across ${formatInt(stats?.raw_monthly_distinct_games ?? 6729)} distinct Steam AppIDs (steam_monthly_players.csv).`}
          />
          <StatCard
            label="Six-month forecasting dataset"
            accent="green"
            status="ready"
            value="538,735"
            badge="6,317 games"
            detail="Eligible examples with ≥ 6 consecutive months ending at month t (250 genuine zero targets retained)."
          />
          <StatCard
            label="Historical coverage"
            accent="cyan"
            status={datasetStatus}
            compactValue
            value="Jul 2012 – Sep 2025"
            badge="158 mos"
            detail={
              stats?.input_month_min && stats?.target_month_max
                ? `Input months ${stats.input_month_min} to ${stats.input_month_max ?? "2025-08"}; target months ${stats.target_month_min ?? "2012-08"} to ${stats.target_month_max}.`
                : "158 monthly target periods from 2012-08 through 2025-09."
            }
          />
          <StatCard
            label="Dataset matching"
            accent="orange"
            status={datasetStatus}
            value="6,372 / 6,729"
            badge="94.69%"
            detail="Dataset 2 games matching Dataset 1 (357 unmatched retained). 6,342 matched games have ≥ 1 post-launch CCU month for Game Comparison."
          />
        </div>
      </section>

      <Panel className="p-5">
        <PanelTitle
          title="Forecasting dataset funnel"
          detail="Exact row transition from raw monthly observations to six-month-eligible next-month forecasting examples. Missing months are never zero-filled."
          action={<StatusPill tone="neutral">Reconciled counts</StatusPill>}
        />
        <ol className="mt-4 space-y-2.5">
          {FUNNEL_STEPS.map((item) => (
            <li
              key={item.stage}
              className="rounded-lg border border-line bg-canvas/45 px-4 py-3.5"
              style={{ borderLeftWidth: 3, borderLeftColor: item.color }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2.5">
                  <span
                    className="rounded bg-raised px-1.5 py-0.5 font-mono text-[0.68rem] font-semibold tabular-nums"
                    style={{ color: item.color }}
                  >
                    {item.step}
                  </span>
                  <span className="text-sm font-semibold text-ink">
                    {item.stage}
                  </span>
                  {item.delta ? (
                    <span className="rounded border border-steam-orange/30 bg-steam-orange/10 px-1.5 py-0.5 font-mono text-[0.65rem] text-steam-orange tabular-nums">
                      {item.delta}
                    </span>
                  ) : null}
                </div>
                <span className="font-mono text-sm font-semibold text-ink tabular-nums">
                  {item.count}{" "}
                  <span className="text-xs font-normal text-faint">
                    ({item.share.toFixed(1)}%)
                  </span>
                </span>
              </div>
              <div className="mt-2.5 h-2 overflow-hidden rounded-sm bg-canvas/85">
                <div
                  className="h-full rounded-sm"
                  style={{
                    width: `${item.share}%`,
                    backgroundColor: item.color,
                  }}
                />
              </div>
              <p className="mt-2 text-xs leading-relaxed text-faint">
                {item.note}
              </p>
            </li>
          ))}
        </ol>
        {dist ? (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 rounded-lg border border-line bg-raised/40 px-3.5 py-2.5 text-xs text-muted">
            <span>
              Full paired target distribution (
              <span className="font-mono text-ink tabular-nums">
                {formatInt(dist.count)}
              </span>{" "}
              pairs)
            </span>
            <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono tabular-nums">
              <span>
                Median{" "}
                <strong className="text-steam-blue">
                  {formatDec(dist.median)}
                </strong>
              </span>
              <span>
                Mean{" "}
                <strong className="text-steam-orange">
                  {formatDec(dist.mean)}
                </strong>
              </span>
              <span>
                Skewness{" "}
                <strong className="text-ink">
                  {formatDec(dist.raw_skewness)}
                </strong>{" "}
                → log1p{" "}
                <strong className="text-steam-green">
                  {formatDec(dist.log1p_skewness)}
                </strong>
              </span>
            </div>
          </div>
        ) : null}
      </Panel>

      <div className="grid gap-4 xl:grid-cols-2">
        <Panel className="p-4 sm:p-5">
          <PanelTitle
            title="Monthly activity"
            detail="Observed target-month game counts alongside median or mean average CCU across 158 target months."
            action={
              <StatusPill
                tone={
                  isLoadingOverview
                    ? "loading"
                    : activity.length > 0
                      ? "neutral"
                      : "unavailable"
                }
              >
                {isLoadingOverview
                  ? "Loading"
                  : activity.length > 0
                    ? `${activity.length} months`
                    : "Unavailable"}
              </StatusPill>
            }
          />
          <MonthlyActivityChart
            activity={activity}
            loading={isLoadingOverview}
          />
        </Panel>

        <Panel className="p-4 sm:p-5">
          <PanelTitle
            title="Chronological dataset splits"
            detail="Time-ordered six-month-eligible splits. Production fitting uses training + validation (496,360 rows); test (42,375 rows) remains held out."
            action={
              <StatusPill
                tone={
                  isLoadingOverview
                    ? "loading"
                    : splits.length > 0
                      ? "neutral"
                      : "unavailable"
                }
              >
                {isLoadingOverview
                  ? "Loading"
                  : splitRowTotal > 0
                    ? `${formatInt(splitRowTotal)} rows`
                    : splits.length > 0
                      ? `${splits.length} splits`
                      : "Unavailable"}
              </StatusPill>
            }
          />
          <ChronologicalSplitsChart
            splits={splits}
            loading={isLoadingOverview}
          />
          <p className="mt-3 rounded-r-md border border-line border-l-2 border-l-steam-blue bg-raised/45 px-3.5 py-2.5 text-xs leading-relaxed text-muted">
            Production artifact note: fitted on{" "}
            <strong className="font-mono text-ink tabular-nums">451,062</strong>{" "}
            training +{" "}
            <strong className="font-mono text-ink tabular-nums">45,298</strong>{" "}
            validation ={" "}
            <strong className="font-mono text-ink tabular-nums">496,360</strong>{" "}
            rows. The{" "}
            <strong className="font-mono text-ink tabular-nums">42,375</strong>
            -row test split is held out, and no standalone held-out test metrics
            CSV exists for the refitted production weights.
          </p>
        </Panel>
      </div>

      <div className="grid gap-4 lg:grid-cols-5">
        <Panel className="p-5 lg:col-span-3">
          <PanelTitle
            title="Production model features"
            detail={
              model
                ? `${model.model_name} · ${model.feature_configuration} · ${model.target_transformation} target · ${model.minimum_history_months} consecutive months minimum.`
                : "Nine past-only forecasting features loaded from the production model artifact."
            }
            action={
              <StatusPill
                tone={
                  isLoadingOverview
                    ? "loading"
                    : model
                      ? "neutral"
                      : "unavailable"
                }
              >
                {isLoadingOverview
                  ? "Loading"
                  : model
                    ? `${model.feature_count} features`
                    : "Unavailable"}
              </StatusPill>
            }
          />
          {groupedFeatures.length > 0 ? (
            <div className="mt-4 grid gap-3 sm:grid-cols-3">
              {groupedFeatures.map((group) => (
                <div
                  key={group.label}
                  className={`rounded-lg border border-line border-t-2 bg-canvas/45 p-3.5 ${group.border}`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <p className="flex items-center gap-1.5 font-mono text-[0.66rem] font-semibold tracking-[0.08em] text-muted uppercase">
                      <span className={`size-1.5 rounded-full ${group.dot}`} />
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
              {isLoadingOverview
                ? "Loading production feature list..."
                : "Production feature metadata is currently unavailable."}
            </p>
          )}
        </Panel>

        <Panel className="p-5 lg:col-span-2">
          <PanelTitle
            title="API endpoints"
            detail="Active FastAPI routes registered in src/launch_advisor/api.py."
            action={
              <StatusPill
                tone={
                  health.status === "loading"
                    ? "loading"
                    : health.status === "connected"
                      ? "connected"
                      : "unavailable"
                }
              >
                {health.status === "loading"
                  ? "Checking"
                  : health.status === "connected"
                    ? "Online"
                    : "Offline"}
              </StatusPill>
            }
          />
          <div className="mt-4 overflow-hidden rounded-lg border border-line bg-canvas/45">
            <ul className="divide-y divide-line/70 text-xs">
              {LIVE_ENDPOINTS.map((endpoint) => (
                <li
                  key={`${endpoint.method}-${endpoint.path}`}
                  className="flex flex-col gap-1 px-3 py-2.5 transition-colors hover:bg-raised/45"
                >
                  <div className="flex items-center gap-2">
                    <span
                      className={`w-11 shrink-0 rounded border py-0.5 text-center font-mono text-[0.62rem] font-semibold tracking-wider ${
                        endpoint.method === "POST"
                          ? "border-steam-orange/35 bg-steam-orange/10 text-steam-orange"
                          : "border-steam-green/35 bg-steam-green/10 text-steam-green"
                      }`}
                    >
                      {endpoint.method}
                    </span>
                    <span className="min-w-0 font-mono text-[0.7rem] break-all text-ink">
                      {endpoint.path}
                    </span>
                  </div>
                  <span className="pl-[3.25rem] text-[0.69rem] text-faint">
                    {endpoint.purpose}
                  </span>
                </li>
              ))}
            </ul>
          </div>
          {health.status === "unavailable" ? (
            <p className="mt-3 text-xs text-steam-orange" role="alert">
              {health.message}
            </p>
          ) : null}
        </Panel>
      </div>
    </div>
  );
}
