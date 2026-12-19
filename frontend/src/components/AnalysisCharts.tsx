import { useMemo, useState, type MouseEvent } from "react";
import type {
  CalendarSeasonalityPoint,
  CcuDistribution,
  CcuGroupSummary,
  FeatureImportanceItem,
  PredictionComparisonSummary,
} from "../lib/api";
import { formatMonthLabel } from "../lib/observations";

const INTEGER_FMT = new Intl.NumberFormat("en");
const DECIMAL_FMT = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
const COMPACT_FMT = new Intl.NumberFormat("en", {
  notation: "compact",
  maximumFractionDigits: 1,
});

function shortMonth(month: string): string {
  const match = /^(\d{4})-(\d{2})$/.exec(month);
  if (!match) {
    return month;
  }
  return new Intl.DateTimeFormat("en", {
    month: "short",
    year: "2-digit",
    timeZone: "UTC",
  }).format(new Date(Date.UTC(Number(match[1]), Number(match[2]) - 1, 1)));
}

function formatAxisValue(value: number): string {
  if (value === 0) {
    return "0";
  }
  if (value < 10) {
    return value.toFixed(1).replace(/\.0$/, "");
  }
  if (value < 1000) {
    return String(Math.round(value));
  }
  return COMPACT_FMT.format(value);
}

export function CcuDistributionChart({
  distribution,
  groups,
}: {
  distribution: CcuDistribution | null;
  groups: CcuGroupSummary[];
}) {
  const quantiles = useMemo(() => {
    if (!distribution) {
      return [];
    }
    const candidates: { label: string; value: number | null }[] = [
      { label: "p25", value: distribution.percentile_25 },
      { label: "Median", value: distribution.median },
      { label: "p75", value: distribution.percentile_75 },
      { label: "Mean", value: distribution.mean },
      { label: "p95", value: distribution.percentile_95 },
      { label: "p99", value: distribution.percentile_99 },
      { label: "Max", value: distribution.maximum },
    ];
    return candidates.filter(
      (item): item is { label: string; value: number } =>
        item.value !== null && Number.isFinite(item.value),
    );
  }, [distribution]);

  if (!distribution || quantiles.length === 0) {
    return (
      <div className="mt-4 grid h-56 place-items-center rounded-lg border border-dashed border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Target CCU distribution summary is unavailable.
      </div>
    );
  }

  const maxLog = Math.max(
    ...quantiles.map((item) => Math.log10(1 + Math.max(0, item.value))),
    1,
  );
  const totalGroupRows = groups.reduce((sum, g) => sum + g.row_count, 0);
  const groupAccents = ["#38bdf8", "#57c98a", "#e59348"] as const;

  return (
    <div className="mt-4 space-y-5">
      <div className="grid gap-2.5 sm:grid-cols-3">
        <div className="rounded-lg border border-line border-t-2 border-t-steam-orange bg-canvas/50 px-3.5 py-2.5">
          <p className="font-mono text-[0.64rem] font-semibold tracking-[0.09em] text-faint uppercase">
            Raw skewness
          </p>
          <p className="mt-1 font-display text-lg font-bold text-steam-orange tabular-nums">
            {distribution.raw_skewness !== null
              ? DECIMAL_FMT.format(distribution.raw_skewness)
              : "Unavailable"}
          </p>
        </div>
        <div className="rounded-lg border border-line border-t-2 border-t-steam-green bg-canvas/50 px-3.5 py-2.5">
          <p className="font-mono text-[0.64rem] font-semibold tracking-[0.09em] text-faint uppercase">
            log1p skewness
          </p>
          <p className="mt-1 font-display text-lg font-bold text-steam-green tabular-nums">
            {distribution.log1p_skewness !== null
              ? DECIMAL_FMT.format(distribution.log1p_skewness)
              : "Unavailable"}
          </p>
        </div>
        <div className="rounded-lg border border-line border-t-2 border-t-steam-blue bg-canvas/50 px-3.5 py-2.5">
          <p className="font-mono text-[0.64rem] font-semibold tracking-[0.09em] text-faint uppercase">
            Genuine zero targets
          </p>
          <p className="mt-1 font-display text-lg font-bold text-ink tabular-nums">
            {distribution.zero_count !== null
              ? INTEGER_FMT.format(distribution.zero_count)
              : "Unavailable"}
            {distribution.zero_percent !== null ? (
              <span className="ml-1.5 font-mono text-xs font-normal text-muted">
                ({distribution.zero_percent.toFixed(2)}%)
              </span>
            ) : null}
          </p>
        </div>
      </div>

      <div className="rounded-lg border border-line bg-canvas/55 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="font-mono text-[0.68rem] font-semibold tracking-[0.1em] text-faint uppercase">
            Target CCU quantile scale (log10(1 + CCU) bar length)
          </p>
          <div className="flex flex-wrap items-center gap-3 text-[0.68rem] text-muted">
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2 rounded-xs bg-steam-blue" />
              Quantile
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2 rounded-xs bg-steam-green" />
              Median
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2 rounded-xs bg-steam-orange" />
              Mean
            </span>
          </div>
        </div>
        <ul className="mt-4 space-y-2.5">
          {quantiles.map((item) => {
            const pct =
              (Math.log10(1 + Math.max(0, item.value)) / maxLog) * 100;
            const isMean = item.label === "Mean";
            const isMedian = item.label === "Median";
            const barColor = isMean
              ? "#e59348"
              : isMedian
                ? "#57c98a"
                : "#66c0f4";
            return (
              <li
                key={item.label}
                className="grid grid-cols-[4.75rem_1fr_6.5rem] items-center gap-3 text-xs"
              >
                <span
                  className={
                    isMean
                      ? "font-semibold text-steam-orange"
                      : isMedian
                        ? "font-semibold text-steam-green"
                        : "text-muted"
                  }
                >
                  {item.label}
                </span>
                <div className="h-2.5 overflow-hidden rounded-sm bg-raised/80">
                  <div
                    className="h-full rounded-sm"
                    style={{
                      width: `${Math.max(pct, 2)}%`,
                      backgroundColor: barColor,
                    }}
                  />
                </div>
                <span className="text-right font-mono text-ink tabular-nums">
                  {DECIMAL_FMT.format(item.value)}
                </span>
              </li>
            );
          })}
        </ul>
      </div>

      {groups.length > 0 ? (
        <div className="grid gap-3 sm:grid-cols-3">
          {groups.map((group, idx) => {
            const share =
              totalGroupRows > 0
                ? ((group.row_count / totalGroupRows) * 100).toFixed(1)
                : "0.0";
            const accentColor = groupAccents[idx % groupAccents.length];
            return (
              <div
                key={group.group}
                className="rounded-lg border border-line bg-canvas/50 p-3.5"
                style={{ borderLeftWidth: 3, borderLeftColor: accentColor }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-display text-sm font-bold text-ink">
                    {group.group} CCU
                  </span>
                  <span
                    className="font-mono text-xs font-semibold tabular-nums"
                    style={{ color: accentColor }}
                  >
                    {share}%
                  </span>
                </div>
                <p className="mt-1 font-mono text-[0.7rem] text-faint">
                  {group.boundary}
                </p>
                <div className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1 border-t border-line/60 pt-2 text-xs text-muted tabular-nums">
                  <span>
                    Median:{" "}
                    <strong className="font-mono text-ink">
                      {DECIMAL_FMT.format(group.target_median)}
                    </strong>
                  </span>
                  <span>
                    Mean:{" "}
                    <strong className="font-mono text-ink">
                      {DECIMAL_FMT.format(group.target_mean)}
                    </strong>
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}

type SeasonalityMetric = "median" | "mean" | "games";

const SEASONALITY_META: Record<
  SeasonalityMetric,
  { label: string; color: string; dotClass: string; unit: string }
> = {
  median: {
    label: "Mean of monthly medians",
    color: "#66c0f4",
    dotClass: "bg-steam-blue",
    unit: "avg median CCU",
  },
  mean: {
    label: "Mean of monthly means",
    color: "#e59348",
    dotClass: "bg-steam-orange",
    unit: "avg mean CCU",
  },
  games: {
    label: "Avg observed games",
    color: "#57c98a",
    dotClass: "bg-steam-green",
    unit: "games / month",
  },
};

export function CalendarSeasonalityChart({
  seasonality,
}: {
  seasonality: CalendarSeasonalityPoint[];
}) {
  const [metric, setMetric] = useState<SeasonalityMetric>("median");
  const [hoveredMonth, setHoveredMonth] = useState<number | null>(null);

  if (seasonality.length === 0) {
    return (
      <div className="mt-4 grid h-48 place-items-center rounded-lg border border-dashed border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Calendar-month seasonality aggregates are unavailable.
      </div>
    );
  }

  const valueFor = (pt: CalendarSeasonalityPoint): number => {
    if (metric === "median") {
      return pt.mean_of_monthly_medians;
    }
    if (metric === "mean") {
      return pt.mean_of_monthly_means;
    }
    return pt.avg_observed_games;
  };

  const maxVal = Math.max(...seasonality.map(valueFor), 1);
  const activeMeta = SEASONALITY_META[metric];
  const barColor = activeMeta.color;
  const activePoint =
    hoveredMonth !== null
      ? seasonality.find((pt) => pt.month_number === hoveredMonth) ?? null
      : null;

  return (
    <div className="mt-4 space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          role="radiogroup"
          aria-label="Seasonal profile metric"
          className="inline-flex flex-wrap gap-1 rounded-lg border border-line bg-canvas/70 p-1"
        >
          {(["median", "mean", "games"] as const).map((id) => {
            const option = SEASONALITY_META[id];
            const selected = metric === id;
            return (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={selected}
                onClick={() => setMetric(id)}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-semibold transition ${
                  selected
                    ? "border-line bg-raised text-ink shadow-sm"
                    : "border-transparent text-faint hover:text-muted"
                }`}
              >
                <span
                  className={`size-1.5 rounded-full ${
                    selected ? option.dotClass : "bg-faint/50"
                  }`}
                />
                {option.label}
              </button>
            );
          })}
        </div>
        <span className="font-mono text-[0.7rem] text-faint tabular-nums">
          {seasonality[0]?.years_observed ?? 0}+ observed years / month
        </span>
      </div>

      <div className="rounded-lg border border-line bg-canvas/55 p-3 sm:p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 font-mono text-[0.68rem] text-faint">
          <span className="inline-flex items-center gap-1.5">
            <span className={`size-2 rounded-xs ${activeMeta.dotClass}`} />
            <span className="text-muted">{activeMeta.label}</span>
            <span>· {activeMeta.unit}</span>
          </span>
          <span className="tabular-nums">
            Peak{" "}
            {metric === "games"
              ? INTEGER_FMT.format(Math.round(maxVal))
              : DECIMAL_FMT.format(maxVal)}
          </span>
        </div>

        <div className="grid grid-cols-3 gap-2 sm:grid-cols-6 lg:grid-cols-12">
          {seasonality.map((point) => {
            const val = valueFor(point);
            const heightPct = Math.max((val / maxVal) * 100, 6);
            const isHovered = hoveredMonth === point.month_number;
            return (
              <div
                key={point.month_number}
                onMouseEnter={() => setHoveredMonth(point.month_number)}
                onMouseLeave={() => setHoveredMonth(null)}
                className={`flex flex-col justify-between rounded-md border p-2 transition ${
                  isHovered
                    ? "border-steam-blue/50 bg-raised/70"
                    : "border-line/80 bg-panel/60"
                }`}
              >
                <div className="flex items-center justify-between gap-1 text-[0.7rem]">
                  <span className="font-semibold text-ink">
                    {point.month_label}
                  </span>
                  <span className="font-mono text-[0.6rem] text-faint tabular-nums">
                    {point.years_observed}y
                  </span>
                </div>
                <div className="my-2.5 flex h-24 items-end justify-center rounded-sm bg-canvas/70 px-1.5 pt-2">
                  <div
                    className="w-full rounded-t-xs transition-all"
                    style={{
                      height: `${heightPct}%`,
                      backgroundColor: barColor,
                      opacity: hoveredMonth === null || isHovered ? 1 : 0.45,
                    }}
                  />
                </div>
                <p className="text-center font-mono text-[0.7rem] text-ink tabular-nums">
                  {metric === "games"
                    ? INTEGER_FMT.format(Math.round(val))
                    : DECIMAL_FMT.format(val)}
                </p>
              </div>
            );
          })}
        </div>
      </div>

      <div className="rounded-lg border border-line bg-canvas/45 px-3.5 py-2.5 text-xs">
        {activePoint ? (
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
            <span className="font-semibold text-ink">
              {activePoint.month_label}{" "}
              <span className="font-mono font-normal text-faint">
                ({activePoint.years_observed} observed years)
              </span>
            </span>
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-muted tabular-nums">
              <span>
                Median avg:{" "}
                <strong className="font-mono text-steam-blue">
                  {DECIMAL_FMT.format(activePoint.mean_of_monthly_medians)}
                </strong>
              </span>
              <span>
                Mean avg:{" "}
                <strong className="font-mono text-steam-orange">
                  {DECIMAL_FMT.format(activePoint.mean_of_monthly_means)}
                </strong>
              </span>
              <span>
                Avg games:{" "}
                <strong className="font-mono text-steam-green">
                  {INTEGER_FMT.format(Math.round(activePoint.avg_observed_games))}
                </strong>
              </span>
            </div>
          </div>
        ) : (
          <p className="text-faint">
            Hover any calendar month to inspect its average monthly median CCU,
            average monthly mean CCU, and average observed game count.
          </p>
        )}
      </div>
    </div>
  );
}

export function FeatureImportanceChart({
  items,
}: {
  items: FeatureImportanceItem[];
}) {
  if (items.length === 0) {
    return (
      <div className="mt-4 grid h-48 place-items-center rounded-lg border border-dashed border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Feature importance values are unavailable.
      </div>
    );
  }

  const maxImportance = Math.max(...items.map((item) => item.importance), 0.01);

  return (
    <ul className="mt-4 space-y-2.5">
      {items.map((item) => {
        const widthPct = (item.importance / maxImportance) * 100;
        const pctLabel = `${(item.importance * 100).toFixed(2)}%`;
        return (
          <li
            key={item.feature}
            className="grid grid-cols-[minmax(9rem,14rem)_1fr_4.5rem] items-center gap-3 text-xs"
          >
            <span className="truncate font-mono text-ink" title={item.feature}>
              {item.feature}
            </span>
            <div className="h-2.5 overflow-hidden rounded-sm bg-raised/80">
              <div
                className="h-full rounded-sm bg-steam-blue"
                style={{ width: `${Math.max(widthPct, 1.5)}%` }}
              />
            </div>
            <span className="text-right font-mono text-muted tabular-nums">
              {pctLabel}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

type ComparisonScale = "median" | "mean";

const SVG_W = 760;
const SVG_H = 290;
const CHART_PAD = { top: 20, right: 20, bottom: 40, left: 62 } as const;
const INNER_W = SVG_W - CHART_PAD.left - CHART_PAD.right;
const INNER_H = SVG_H - CHART_PAD.top - CHART_PAD.bottom;

export function ActualVsPredictedChart({
  comparison,
}: {
  comparison: PredictionComparisonSummary | null;
}) {
  const [scale, setScale] = useState<ComparisonScale>("median");
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const series = useMemo(
    () => comparison?.monthly_series ?? [],
    [comparison],
  );

  const maxVal = useMemo(() => {
    let highest = 0;
    for (const pt of series) {
      const actual =
        scale === "median" ? pt.median_actual_ccu : pt.mean_actual_ccu;
      const pred =
        scale === "median" ? pt.median_predicted_ccu : pt.mean_predicted_ccu;
      highest = Math.max(highest, actual, pred);
    }
    return highest > 0 ? highest * 1.08 : 10;
  }, [scale, series]);

  if (!comparison || series.length === 0) {
    return (
      <div className="mt-4 grid h-64 place-items-center rounded-lg border border-dashed border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Actual-versus-predicted summary is unavailable.
      </div>
    );
  }

  const count = series.length;
  const xFor = (idx: number) =>
    count <= 1
      ? CHART_PAD.left + INNER_W / 2
      : CHART_PAD.left + (idx / (count - 1)) * INNER_W;
  const yFor = (val: number) =>
    CHART_PAD.top + INNER_H - (val / maxVal) * INNER_H;

  const actualPath = series
    .map((pt, idx) => {
      const v = scale === "median" ? pt.median_actual_ccu : pt.mean_actual_ccu;
      return `${idx === 0 ? "M" : "L"}${xFor(idx).toFixed(1)},${yFor(v).toFixed(1)}`;
    })
    .join(" ");

  const predPath = series
    .map((pt, idx) => {
      const v =
        scale === "median" ? pt.median_predicted_ccu : pt.mean_predicted_ccu;
      return `${idx === 0 ? "M" : "L"}${xFor(idx).toFixed(1)},${yFor(v).toFixed(1)}`;
    })
    .join(" ");

  const activePoint =
    hoveredIdx !== null && hoveredIdx >= 0 && hoveredIdx < count
      ? series[hoveredIdx]
      : null;

  function onMouseMove(event: MouseEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    const svgX = ((event.clientX - rect.left) / rect.width) * SVG_W;
    if (svgX < CHART_PAD.left || svgX > SVG_W - CHART_PAD.right) {
      setHoveredIdx(null);
      return;
    }
    if (count <= 1) {
      setHoveredIdx(0);
      return;
    }
    const ratio = (svgX - CHART_PAD.left) / INNER_W;
    setHoveredIdx(
      Math.max(0, Math.min(count - 1, Math.round(ratio * (count - 1)))),
    );
  }

  return (
    <div className="mt-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          role="radiogroup"
          aria-label="Actual versus predicted aggregate"
          className="inline-flex gap-1 rounded-lg border border-line bg-canvas/70 p-1"
        >
          {(
            [
              { id: "median", label: "Monthly median CCU" },
              { id: "mean", label: "Monthly mean CCU" },
            ] as const
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              role="radio"
              aria-checked={scale === opt.id}
              onClick={() => setScale(opt.id)}
              className={`cursor-pointer rounded-md border px-2.5 py-1 text-xs font-semibold transition ${
                scale === opt.id
                  ? "border-line bg-raised text-ink shadow-sm"
                  : "border-transparent text-faint hover:text-muted"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded-full bg-steam-blue" />
            Actual CCU
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 border-t-2 border-dashed border-steam-green" />
            Predicted CCU
          </span>
        </div>
      </div>

      <div className="rounded-lg border border-line bg-canvas/55 p-2.5 sm:p-3">
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-1 font-mono text-[0.68rem] text-faint">
          <span>
            {count} test months · {scale === "median" ? "median" : "mean"} CCU
          </span>
          <span className="tabular-nums">
            Peak {formatAxisValue(maxVal / 1.08)}
          </span>
        </div>

        <svg
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label="Monthly actual versus predicted CCU chart"
          onMouseMove={onMouseMove}
          onMouseLeave={() => setHoveredIdx(null)}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const raw = fraction * maxVal;
            const y = yFor(raw);
            return (
              <g key={fraction}>
                <line
                  x1={CHART_PAD.left}
                  x2={SVG_W - CHART_PAD.right}
                  y1={y}
                  y2={y}
                  stroke="#2d333f"
                  strokeOpacity={fraction === 0 ? "1" : "0.65"}
                  strokeDasharray={fraction === 0 ? undefined : "3 4"}
                />
                <text
                  x={CHART_PAD.left - 8}
                  y={y + 4}
                  textAnchor="end"
                  fill="#7c8799"
                  fontSize="10.5"
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {formatAxisValue(raw)}
                </text>
              </g>
            );
          })}

          <line
            x1={CHART_PAD.left}
            x2={CHART_PAD.left}
            y1={CHART_PAD.top}
            y2={CHART_PAD.top + INNER_H}
            stroke="#2d333f"
          />

          {series.map((pt, idx) => {
            const showTick = count <= 12 || idx % 2 === 0 || idx === count - 1;
            if (!showTick) {
              return null;
            }
            const x = xFor(idx);
            return (
              <g key={pt.month}>
                <line
                  x1={x}
                  x2={x}
                  y1={CHART_PAD.top + INNER_H}
                  y2={CHART_PAD.top + INNER_H + 5}
                  stroke="#2d333f"
                />
                <text
                  x={x}
                  y={CHART_PAD.top + INNER_H + 20}
                  textAnchor="middle"
                  fill="#7c8799"
                  fontSize="10.5"
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {shortMonth(pt.month)}
                </text>
              </g>
            );
          })}

          {activePoint && hoveredIdx !== null ? (
            <line
              x1={xFor(hoveredIdx)}
              x2={xFor(hoveredIdx)}
              y1={CHART_PAD.top}
              y2={CHART_PAD.top + INNER_H}
              stroke="#66c0f4"
              strokeOpacity="0.45"
              strokeDasharray="4 4"
            />
          ) : null}

          <path
            d={actualPath}
            fill="none"
            stroke="#66c0f4"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <path
            d={predPath}
            fill="none"
            stroke="#57c98a"
            strokeWidth="2.3"
            strokeDasharray="5 3"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {series.map((pt, idx) => {
            const aVal =
              scale === "median" ? pt.median_actual_ccu : pt.mean_actual_ccu;
            const pVal =
              scale === "median"
                ? pt.median_predicted_ccu
                : pt.mean_predicted_ccu;
            const r = hoveredIdx === idx ? 4.6 : 2.9;
            return (
              <g key={pt.month}>
                <circle
                  cx={xFor(idx)}
                  cy={yFor(aVal)}
                  r={r}
                  fill="#66c0f4"
                  stroke="#0e1015"
                  strokeWidth="1.4"
                />
                <circle
                  cx={xFor(idx)}
                  cy={yFor(pVal)}
                  r={r}
                  fill="#57c98a"
                  stroke="#0e1015"
                  strokeWidth="1.4"
                />
              </g>
            );
          })}
        </svg>
      </div>

      <div className="rounded-lg border border-line bg-canvas/45 px-3.5 py-2.5 text-xs">
        {activePoint ? (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="font-semibold text-ink">
              {formatMonthLabel(activePoint.month)}{" "}
              <span className="font-mono font-normal text-faint">
                ({activePoint.month}) ·{" "}
                {INTEGER_FMT.format(activePoint.observation_count)} rows
              </span>
            </span>
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-muted tabular-nums">
              <span>
                Actual ({scale}):{" "}
                <strong className="font-mono text-steam-blue">
                  {DECIMAL_FMT.format(
                    scale === "median"
                      ? activePoint.median_actual_ccu
                      : activePoint.mean_actual_ccu,
                  )}
                </strong>
              </span>
              <span>
                Predicted ({scale}):{" "}
                <strong className="font-mono text-steam-green">
                  {DECIMAL_FMT.format(
                    scale === "median"
                      ? activePoint.median_predicted_ccu
                      : activePoint.mean_predicted_ccu,
                  )}
                </strong>
              </span>
              <span>
                Diff (pred − act):{" "}
                <strong className="font-mono text-steam-orange">
                  {(() => {
                    const diff =
                      (scale === "median"
                        ? activePoint.median_predicted_ccu
                        : activePoint.mean_predicted_ccu) -
                      (scale === "median"
                        ? activePoint.median_actual_ccu
                        : activePoint.mean_actual_ccu);
                    return `${diff > 0 ? "+" : ""}${DECIMAL_FMT.format(diff)}`;
                  })()}
                </strong>
              </span>
              <span>
                MAE:{" "}
                <strong className="font-mono text-ink">
                  {DECIMAL_FMT.format(activePoint.mae)}
                </strong>
              </span>
            </div>
          </div>
        ) : (
          <p className="text-faint">
            Hover over a test month to compare actual vs predicted CCU, signed
            difference, and monthly MAE.
          </p>
        )}
      </div>
    </div>
  );
}

function residualBucketColor(bucketLabel: string): string {
  if (bucketLabel.includes("-1 <=") || bucketLabel.includes("±1")) {
    return "#57c98a";
  }
  if (bucketLabel.includes("10") || bucketLabel.includes("100")) {
    return "#e59348";
  }
  return "#66c0f4";
}

export function ResidualBucketsChart({
  comparison,
}: {
  comparison: PredictionComparisonSummary | null;
}) {
  if (!comparison || comparison.residual_buckets.length === 0) {
    return (
      <div className="mt-4 grid h-52 place-items-center rounded-lg border border-dashed border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Prediction error distribution is unavailable.
      </div>
    );
  }

  const statItems = [
    {
      label: "MAE",
      value: DECIMAL_FMT.format(comparison.mae),
      accent: "border-t-steam-orange text-steam-orange",
    },
    {
      label: "Median AE",
      value: DECIMAL_FMT.format(comparison.median_absolute_error),
      accent: "border-t-steam-green text-steam-green",
    },
    {
      label: "p10 residual",
      value: DECIMAL_FMT.format(comparison.p10_residual),
      accent: "border-t-steam-cyan text-ink",
    },
    {
      label: "Median residual",
      value: DECIMAL_FMT.format(comparison.median_residual),
      accent: "border-t-steam-blue text-steam-blue",
    },
    {
      label: "p90 residual",
      value: DECIMAL_FMT.format(comparison.p90_residual),
      accent: "border-t-steam-purple text-ink",
    },
    {
      label: "Observations",
      value: INTEGER_FMT.format(comparison.total_observations),
      accent: "border-t-line text-ink",
    },
  ];

  return (
    <div className="mt-4 space-y-5">
      <dl className="grid gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
        {statItems.map((item) => (
          <div
            key={item.label}
            className={`rounded-lg border border-line border-t-2 bg-canvas/50 px-3.5 py-3 ${item.accent.split(" ")[0]}`}
          >
            <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.08em] text-faint uppercase">
              {item.label}
            </dt>
            <dd
              className={`mt-1.5 font-display text-lg font-bold tabular-nums ${item.accent.split(" ")[1]}`}
            >
              {item.value}
            </dd>
          </div>
        ))}
      </dl>

      <div className="rounded-lg border border-line bg-canvas/55 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 font-mono text-[0.68rem] text-faint">
          <span>Error bucket share (predicted − actual CCU)</span>
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2 rounded-xs bg-steam-green" />
              Within ±1
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2 rounded-xs bg-steam-blue" />
              Moderate
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2 rounded-xs bg-steam-orange" />
              Tail
            </span>
          </div>
        </div>
        <ul className="space-y-2.5">
          {comparison.residual_buckets.map((bucket) => {
            const color = residualBucketColor(bucket.bucket);
            return (
              <li
                key={bucket.bucket}
                className="grid grid-cols-[minmax(9rem,12.5rem)_1fr_8.5rem] items-center gap-3 text-xs"
              >
                <span className="font-mono text-ink">{bucket.bucket}</span>
                <div className="h-2.5 overflow-hidden rounded-sm bg-raised/80">
                  <div
                    className="h-full rounded-sm"
                    style={{
                      width: `${Math.max(bucket.share_percent, 1.5)}%`,
                      backgroundColor: color,
                    }}
                  />
                </div>
                <span className="text-right font-mono text-muted tabular-nums">
                  <strong className="text-ink">
                    {bucket.share_percent.toFixed(1)}%
                  </strong>{" "}
                  ({INTEGER_FMT.format(bucket.observation_count)})
                </span>
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
}
