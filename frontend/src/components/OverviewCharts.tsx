import { useMemo, useState, type MouseEvent } from "react";
import type { ChronologicalSplit, MonthlyActivityPoint } from "../lib/api";
import { formatMonthLabel } from "../lib/observations";

type ActivityMetric = "median" | "mean" | "games";

const CHART_WIDTH = 720;
const CHART_HEIGHT = 270;
const PAD = {
  top: 18,
  right: 18,
  bottom: 38,
  left: 60,
} as const;
const PLOT_WIDTH = CHART_WIDTH - PAD.left - PAD.right;
const PLOT_HEIGHT = CHART_HEIGHT - PAD.top - PAD.bottom;

const INTEGER_FORMATTER = new Intl.NumberFormat("en");
const DECIMAL_FORMATTER = new Intl.NumberFormat("en", {
  maximumFractionDigits: 2,
});
const COMPACT_FORMATTER = new Intl.NumberFormat("en", {
  notation: "compact",
  maximumFractionDigits: 1,
});

function pickTickIndexes(length: number, maxTicks = 7): number[] {
  if (length <= 0) {
    return [];
  }
  if (length <= maxTicks) {
    return Array.from({ length }, (_, idx) => idx);
  }
  const indexes = new Set<number>([0, length - 1]);
  const step = (length - 1) / (maxTicks - 1);
  for (let i = 1; i < maxTicks - 1; i += 1) {
    indexes.add(Math.round(i * step));
  }
  return Array.from(indexes).sort((a, b) => a - b);
}

function shortMonthLabel(month: string): string {
  const match = /^(\d{4})-(\d{2})$/.exec(month);
  if (!match) {
    return month;
  }
  const year = Number(match[1]);
  const monthNum = Number(match[2]);
  return new Intl.DateTimeFormat("en", {
    month: "short",
    year: "2-digit",
    timeZone: "UTC",
  }).format(new Date(Date.UTC(year, monthNum - 1, 1)));
}

function formatAxisTick(value: number): string {
  if (value === 0) {
    return "0";
  }
  if (value < 10) {
    return value.toFixed(1).replace(/\.0$/, "");
  }
  if (value < 1000) {
    return String(Math.round(value));
  }
  return COMPACT_FORMATTER.format(value);
}

const METRIC_META: Record<
  ActivityMetric,
  { label: string; color: string; dotClass: string; unit: string }
> = {
  median: {
    label: "Median CCU",
    color: "#66c0f4",
    dotClass: "bg-steam-blue",
    unit: "median avg concurrent players / game",
  },
  mean: {
    label: "Mean CCU",
    color: "#e59348",
    dotClass: "bg-steam-orange",
    unit: "mean avg concurrent players / game",
  },
  games: {
    label: "Observed games",
    color: "#57c98a",
    dotClass: "bg-steam-green",
    unit: "distinct observed games / month",
  },
};

function metricValue(point: MonthlyActivityPoint, metric: ActivityMetric): number {
  if (metric === "median") {
    return point.median_target_ccu;
  }
  if (metric === "mean") {
    return point.mean_target_ccu;
  }
  return point.observed_games;
}

export function MonthlyActivityChart({
  activity,
  loading,
}: {
  activity: MonthlyActivityPoint[];
  loading: boolean;
}) {
  const [metric, setMetric] = useState<ActivityMetric>("median");
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  const maxValue = useMemo(() => {
    let highest = 0;
    for (const point of activity) {
      const value = metricValue(point, metric);
      if (Number.isFinite(value) && value > highest) {
        highest = value;
      }
    }
    return highest > 0 ? highest * 1.08 : 10;
  }, [activity, metric]);

  if (loading) {
    return (
      <div className="mt-4 grid h-64 place-items-center rounded-lg border border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Loading monthly activity summary…
      </div>
    );
  }

  if (activity.length === 0) {
    return (
      <div className="mt-4 grid h-64 place-items-center rounded-lg border border-dashed border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Monthly activity data is unavailable.
      </div>
    );
  }

  const count = activity.length;
  const xForIndex = (index: number) =>
    count <= 1
      ? PAD.left + PLOT_WIDTH / 2
      : PAD.left + (index / (count - 1)) * PLOT_WIDTH;

  const yForValue = (value: number) =>
    PAD.top + PLOT_HEIGHT - (value / maxValue) * PLOT_HEIGHT;

  const activeMeta = METRIC_META[metric];
  const lineColor = activeMeta.color;
  const gradientId = `activity-area-${metric}`;
  const pathData = activity
    .map((point, index) => {
      const x = xForIndex(index).toFixed(1);
      const y = yForValue(metricValue(point, metric)).toFixed(1);
      return `${index === 0 ? "M" : "L"}${x},${y}`;
    })
    .join(" ");

  const areaPath =
    count > 1
      ? `${pathData} L${xForIndex(count - 1).toFixed(1)},${(PAD.top + PLOT_HEIGHT).toFixed(1)} L${xForIndex(0).toFixed(1)},${(PAD.top + PLOT_HEIGHT).toFixed(1)} Z`
      : "";

  const xTicks = pickTickIndexes(count, 7);
  const yFractions = [0, 0.25, 0.5, 0.75, 1];
  const activePoint =
    hoveredIndex !== null && hoveredIndex >= 0 && hoveredIndex < count
      ? activity[hoveredIndex]
      : null;

  function onMouseMove(event: MouseEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    const svgX = ((event.clientX - rect.left) / rect.width) * CHART_WIDTH;
    if (svgX < PAD.left || svgX > CHART_WIDTH - PAD.right) {
      setHoveredIndex(null);
      return;
    }
    if (count <= 1) {
      setHoveredIndex(0);
      return;
    }
    const ratio = (svgX - PAD.left) / PLOT_WIDTH;
    const nearest = Math.max(
      0,
      Math.min(count - 1, Math.round(ratio * (count - 1))),
    );
    setHoveredIndex(nearest);
  }

  return (
    <div className="mt-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          role="radiogroup"
          aria-label="Monthly activity metric"
          className="inline-flex flex-wrap gap-1 rounded-lg border border-line bg-canvas/70 p-1"
        >
          {(["median", "mean", "games"] as const).map((id) => {
            const option = METRIC_META[id];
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
          {count} months ({activity[0]?.month} – {activity.at(-1)?.month})
        </span>
      </div>

      <div className="rounded-lg border border-line bg-canvas/55 p-2.5 sm:p-3">
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-1 text-[0.7rem] text-faint">
          <span className="inline-flex items-center gap-1.5">
            <span className={`h-0.5 w-3 rounded-full ${activeMeta.dotClass}`} />
            <span className="font-medium text-muted">{activeMeta.label}</span>
            <span>· {activeMeta.unit}</span>
          </span>
          <span className="font-mono tabular-nums">
            Peak {formatAxisTick(maxValue / 1.08)}
          </span>
        </div>

        <svg
          viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label="Monthly dataset activity chart"
          onMouseMove={onMouseMove}
          onMouseLeave={() => setHoveredIndex(null)}
        >
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={lineColor} stopOpacity="0.22" />
              <stop offset="100%" stopColor={lineColor} stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {yFractions.map((fraction) => {
            const raw = fraction * maxValue;
            const y = yForValue(raw);
            return (
              <g key={fraction}>
                <line
                  x1={PAD.left}
                  x2={CHART_WIDTH - PAD.right}
                  y1={y}
                  y2={y}
                  stroke="#2d333f"
                  strokeOpacity={fraction === 0 ? "1" : "0.65"}
                  strokeDasharray={fraction === 0 ? undefined : "3 4"}
                />
                <text
                  x={PAD.left - 8}
                  y={y + 4}
                  textAnchor="end"
                  fill="#7c8799"
                  fontSize="10.5"
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {formatAxisTick(raw)}
                </text>
              </g>
            );
          })}

          <line
            x1={PAD.left}
            x2={PAD.left}
            y1={PAD.top}
            y2={PAD.top + PLOT_HEIGHT}
            stroke="#2d333f"
          />

          {xTicks.map((idx) => {
            const month = activity[idx]?.month ?? "";
            const x = xForIndex(idx);
            return (
              <g key={month}>
                <line
                  x1={x}
                  x2={x}
                  y1={PAD.top + PLOT_HEIGHT}
                  y2={PAD.top + PLOT_HEIGHT + 5}
                  stroke="#2d333f"
                />
                <text
                  x={x}
                  y={PAD.top + PLOT_HEIGHT + 20}
                  textAnchor="middle"
                  fill="#7c8799"
                  fontSize="10.5"
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {shortMonthLabel(month)}
                </text>
              </g>
            );
          })}

          {areaPath ? <path d={areaPath} fill={`url(#${gradientId})`} /> : null}

          <path
            d={pathData}
            fill="none"
            stroke={lineColor}
            strokeWidth="2.1"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {activePoint && hoveredIndex !== null ? (
            <>
              <line
                x1={xForIndex(hoveredIndex)}
                x2={xForIndex(hoveredIndex)}
                y1={PAD.top}
                y2={PAD.top + PLOT_HEIGHT}
                stroke={lineColor}
                strokeOpacity="0.5"
                strokeDasharray="4 4"
              />
              <circle
                cx={xForIndex(hoveredIndex)}
                cy={yForValue(metricValue(activePoint, metric))}
                r="4.2"
                fill={lineColor}
                stroke="#0e1015"
                strokeWidth="1.75"
              />
            </>
          ) : null}
        </svg>
      </div>

      <div className="rounded-lg border border-line bg-canvas/45 px-3.5 py-2.5 text-xs">
        {activePoint ? (
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5">
            <span className="font-semibold text-ink">
              {formatMonthLabel(activePoint.month)}{" "}
              <span className="font-mono font-normal text-faint">
                ({activePoint.month})
              </span>
            </span>
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-muted tabular-nums">
              <span className="inline-flex items-center gap-1.5">
                <span className="size-1.5 rounded-full bg-steam-green" />
                Games:{" "}
                <strong className="font-mono text-ink">
                  {INTEGER_FORMATTER.format(activePoint.observed_games)}
                </strong>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="size-1.5 rounded-full bg-steam-blue" />
                Median CCU:{" "}
                <strong className="font-mono text-ink">
                  {DECIMAL_FORMATTER.format(activePoint.median_target_ccu)}
                </strong>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="size-1.5 rounded-full bg-steam-orange" />
                Mean CCU:{" "}
                <strong className="font-mono text-ink">
                  {DECIMAL_FORMATTER.format(activePoint.mean_target_ccu)}
                </strong>
              </span>
            </div>
          </div>
        ) : (
          <p className="text-faint">
            Hover across the timeline for exact monthly game counts, median CCU,
            and mean CCU. Median CCU stays readable despite extreme high-CCU
            outliers.
          </p>
        )}
      </div>
    </div>
  );
}

const SPLIT_COLORS: Record<string, string> = {
  training: "#66c0f4",
  validation: "#57c98a",
  test: "#e59348",
};

function formatSplitLabel(split: string): string {
  return split.charAt(0).toUpperCase() + split.slice(1);
}

function formatSplitRange(split: ChronologicalSplit): string {
  if (split.target_month_start && split.target_month_end) {
    return `${split.target_month_start} – ${split.target_month_end}`;
  }
  if (split.target_month_end) {
    return `Through ${split.target_month_end}`;
  }
  if (split.target_month_start) {
    return `From ${split.target_month_start}`;
  }
  return "Date range unavailable";
}

export function ChronologicalSplitsChart({
  splits,
  loading,
}: {
  splits: ChronologicalSplit[];
  loading: boolean;
}) {
  if (loading) {
    return (
      <div className="mt-4 grid h-64 place-items-center rounded-lg border border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Loading chronological splits…
      </div>
    );
  }

  if (splits.length === 0) {
    return (
      <div className="mt-4 grid h-64 place-items-center rounded-lg border border-dashed border-line bg-canvas/45 px-4 text-center text-sm text-muted">
        Chronological split summary is unavailable.
      </div>
    );
  }

  const totalRows = splits.reduce((sum, item) => sum + item.row_count, 0);

  return (
    <div className="mt-4 space-y-4">
      <div>
        <div
          className="flex h-3.5 w-full overflow-hidden rounded-sm border border-line bg-canvas/75"
          role="img"
          aria-label="Chronological dataset split proportions"
        >
          {splits.map((split, index) => {
            const share = totalRows > 0 ? (split.row_count / totalRows) * 100 : 0;
            const color = SPLIT_COLORS[split.split.toLowerCase()] ?? "#66c0f4";
            return (
              <div
                key={split.split}
                style={{
                  width: `${share}%`,
                  backgroundColor: color,
                }}
                className={index > 0 ? "border-l border-canvas" : ""}
                title={`${formatSplitLabel(split.split)}: ${INTEGER_FORMATTER.format(split.row_count)} rows (${share.toFixed(1)}%)`}
              />
            );
          })}
        </div>
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[0.7rem] text-faint">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            {splits.map((split) => {
              const share =
                totalRows > 0 ? (split.row_count / totalRows) * 100 : 0;
              const color = SPLIT_COLORS[split.split.toLowerCase()] ?? "#66c0f4";
              return (
                <span
                  key={split.split}
                  className="inline-flex items-center gap-1.5 text-muted"
                >
                  <span
                    className="size-2 rounded-xs"
                    style={{ backgroundColor: color }}
                  />
                  <span>{formatSplitLabel(split.split)}</span>
                  <span className="font-mono text-faint tabular-nums">
                    {share.toFixed(1)}%
                  </span>
                </span>
              );
            })}
          </div>
          <span className="font-mono">Chronological order →</span>
        </div>
      </div>

      <ul className="space-y-2.5">
        {splits.map((split) => {
          const share = totalRows > 0 ? (split.row_count / totalRows) * 100 : 0;
          const color = SPLIT_COLORS[split.split.toLowerCase()] ?? "#66c0f4";
          return (
            <li
              key={split.split}
              className="rounded-lg border border-line bg-canvas/45 px-3.5 py-3"
              style={{ borderLeftWidth: 3, borderLeftColor: color }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-semibold text-ink">
                    {formatSplitLabel(split.split)}
                  </span>
                  <span className="rounded border border-line bg-raised/70 px-2 py-0.5 font-mono text-[0.7rem] text-muted tabular-nums">
                    {formatSplitRange(split)}
                  </span>
                </div>
                <span className="font-mono text-xs font-medium text-ink tabular-nums">
                  {INTEGER_FORMATTER.format(split.row_count)} rows{" "}
                  <span className="font-normal text-faint">
                    ({share.toFixed(1)}%)
                  </span>
                </span>
              </div>
              <div className="mt-2 h-1.5 overflow-hidden rounded-sm bg-canvas/85">
                <div
                  className="h-full rounded-sm"
                  style={{
                    width: `${share}%`,
                    backgroundColor: color,
                  }}
                />
              </div>
              <p className="mt-1.5 text-xs text-faint tabular-nums">
                {INTEGER_FORMATTER.format(split.game_count)} distinct games in
                this window
              </p>
            </li>
          );
        })}
      </ul>

      <p className="text-xs leading-relaxed text-faint">
        Split sizes show chronological data coverage for 6-month-history
        modeling (training + validation fit the production model; test is held
        out) and do not represent model accuracy.
      </p>
    </div>
  );
}
