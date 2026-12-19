import { useMemo, useState, type MouseEvent } from "react";
import type { CcuComparison } from "../lib/api";
import { formatMonthLabel } from "../lib/observations";

const SERIES_COLORS = [
  "#9fd4ea",
  "#8fcec0",
  "#d7be8d",
  "#c4a7e7",
  "#e89c8a",
  "#8eb4e6",
] as const;

const CHART_WIDTH = 840;
const CHART_HEIGHT = 320;
const PAD = {
  top: 20,
  right: 20,
  bottom: 42,
  left: 68,
} as const;

const PLOT_WIDTH = CHART_WIDTH - PAD.left - PAD.right;
const PLOT_HEIGHT = CHART_HEIGHT - PAD.top - PAD.bottom;

const COMPACT_NUMBER = new Intl.NumberFormat("en", {
  notation: "compact",
  maximumFractionDigits: 1,
});

const FULL_NUMBER = new Intl.NumberFormat("en", {
  maximumFractionDigits: 2,
});

type ScaleMode = "linear" | "log";

function seriesColor(index: number): string {
  return SERIES_COLORS[index % SERIES_COLORS.length] ?? "#9fd4ea";
}

function formatAxisTick(value: number): string {
  if (value === 0) {
    return "0";
  }
  if (value < 1000) {
    return String(Math.round(value));
  }
  return COMPACT_NUMBER.format(value);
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

function transformValue(value: number, scale: ScaleMode): number {
  return scale === "log" ? Math.log10(1 + value) : value;
}

function buildSegments(
  values: ReadonlyArray<number | null>,
  xForIndex: (index: number) => number,
  yForValue: (value: number) => number,
): { path: string; points: { x: number; y: number; index: number }[] }[] {
  const segments: { path: string; points: { x: number; y: number; index: number }[] }[] = [];
  let current: { x: number; y: number; index: number }[] = [];

  for (let index = 0; index < values.length; index += 1) {
    const value = values[index];
    if (value === null || value === undefined || !Number.isFinite(value)) {
      if (current.length > 0) {
        segments.push({
          path: current
            .map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
            .join(" "),
          points: current,
        });
        current = [];
      }
      continue;
    }

    current.push({
      x: xForIndex(index),
      y: yForValue(value),
      index,
    });
  }

  if (current.length > 0) {
    segments.push({
      path: current
        .map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
        .join(" "),
      points: current,
    });
  }

  return segments;
}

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

export function CcuComparisonChart({
  comparison,
}: {
  comparison: CcuComparison;
}) {
  const [hiddenAppIds, setHiddenAppIds] = useState<Set<number>>(() => new Set());
  const [hoveredAppId, setHoveredAppId] = useState<number | null>(null);
  const [hoveredMonthIndex, setHoveredMonthIndex] = useState<number | null>(null);
  const [scale, setScale] = useState<ScaleMode>("linear");

  const seriesWithColors = useMemo(
    () =>
      comparison.series.map((series, index) => ({
        series,
        color: seriesColor(index),
      })),
    [comparison.series],
  );

  const anySeriesHasData = comparison.series.some(
    (series) =>
      series.has_ccu_history &&
      series.values.some((value) => value !== null && Number.isFinite(value)),
  );

  const visibleEntries = useMemo(
    () =>
      seriesWithColors.filter(
        ({ series }) => series.has_ccu_history && !hiddenAppIds.has(series.app_id),
      ),
    [hiddenAppIds, seriesWithColors],
  );

  const { maxRawValue, yTicks } = useMemo(() => {
    let maxVal = 0;
    for (const { series } of visibleEntries) {
      for (const value of series.values) {
        if (value !== null && Number.isFinite(value) && value > maxVal) {
          maxVal = value;
        }
      }
    }
    const ceiling = maxVal > 0 ? maxVal * 1.08 : 10;
    const tickFractions = [0, 0.25, 0.5, 0.75, 1];
    const ticks = tickFractions.map((fraction) => {
      if (scale === "log") {
        const logMax = Math.log10(1 + ceiling);
        const raw = Math.max(0, Math.pow(10, fraction * logMax) - 1);
        return { fraction, raw };
      }
      return { fraction, raw: fraction * ceiling };
    });
    return { maxRawValue: ceiling, yTicks: ticks };
  }, [scale, visibleEntries]);

  function toggleSeries(appId: number) {
    setHiddenAppIds((current) => {
      const next = new Set(current);
      if (next.has(appId)) {
        next.delete(appId);
      } else {
        next.add(appId);
      }
      return next;
    });
  }

  if (comparison.months.length === 0 || !anySeriesHasData) {
    return (
      <div className="mt-5 rounded-xl border border-dashed border-line bg-canvas/35 px-5 py-10 text-center">
        <p className="text-sm font-medium text-ink">
          No historical CCU observations available
        </p>
        <p className="mt-1.5 text-sm text-muted">
          Neither the selected game nor its similar recommendations have monthly
          average CCU records in Dataset 2.
        </p>
      </div>
    );
  }

  const monthCount = comparison.months.length;
  const xForIndex = (index: number): number => {
    if (monthCount <= 1) {
      return PAD.left + PLOT_WIDTH / 2;
    }
    return PAD.left + (index / (monthCount - 1)) * PLOT_WIDTH;
  };

  const maxTransformed = transformValue(maxRawValue, scale);
  const yForValue = (value: number): number => {
    const ratio =
      maxTransformed > 0 ? transformValue(value, scale) / maxTransformed : 0;
    return PAD.top + PLOT_HEIGHT - ratio * PLOT_HEIGHT;
  };

  const xTickIndexes = pickTickIndexes(monthCount);
  const activeMonthIndex =
    hoveredMonthIndex !== null &&
    hoveredMonthIndex >= 0 &&
    hoveredMonthIndex < monthCount
      ? hoveredMonthIndex
      : null;

  function handleMouseMove(event: MouseEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    const svgX = ((event.clientX - rect.left) / rect.width) * CHART_WIDTH;
    if (svgX < PAD.left || svgX > CHART_WIDTH - PAD.right) {
      setHoveredMonthIndex(null);
      return;
    }
    if (monthCount <= 1) {
      setHoveredMonthIndex(0);
      return;
    }
    const ratio = (svgX - PAD.left) / PLOT_WIDTH;
    const nearest = Math.max(
      0,
      Math.min(monthCount - 1, Math.round(ratio * (monthCount - 1))),
    );
    setHoveredMonthIndex(nearest);
  }

  return (
    <div className="mt-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-2">
          {seriesWithColors.map(({ series, color }) => {
            const isHidden = hiddenAppIds.has(series.app_id);
            const noData = !series.has_ccu_history;
            return (
              <button
                key={series.app_id}
                type="button"
                disabled={noData}
                onClick={() => toggleSeries(series.app_id)}
                onMouseEnter={() => {
                  if (!noData) {
                    setHoveredAppId(series.app_id);
                  }
                }}
                onMouseLeave={() => setHoveredAppId(null)}
                aria-pressed={!isHidden && !noData}
                className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs transition ${
                  noData
                    ? "cursor-not-allowed border-line/70 bg-canvas/30 text-faint opacity-70"
                    : isHidden
                      ? "cursor-pointer border-line bg-canvas/30 text-faint hover:text-muted"
                      : "cursor-pointer border-line bg-raised/80 text-ink hover:border-accent/50"
                }`}
              >
                <span
                  className="size-2.5 shrink-0 rounded-full"
                  style={{
                    backgroundColor: noData || isHidden ? "transparent" : color,
                    border: `1.5px solid ${noData ? "#73869b" : color}`,
                  }}
                />
                <span className="max-w-[14rem] truncate font-medium">
                  {series.name}
                </span>
                <span className="text-[0.68rem] text-faint">
                  {noData
                    ? "No CCU"
                    : series.role === "selected"
                      ? "Selected"
                      : `${series.observed_months}m`}
                </span>
              </button>
            );
          })}
          {hiddenAppIds.size > 0 ? (
            <button
              type="button"
              onClick={() => setHiddenAppIds(new Set())}
              className="cursor-pointer rounded-full border border-line px-2.5 py-1 text-xs text-accent hover:border-accent/50"
            >
              Show all
            </button>
          ) : null}
        </div>

        <div
          className="inline-flex rounded-xl border border-line bg-canvas/50 p-0.5 text-xs"
          role="group"
          aria-label="Chart Y-axis scale"
        >
          {(["linear", "log"] as const).map((option) => (
            <button
              key={option}
              type="button"
              onClick={() => setScale(option)}
              aria-pressed={scale === option}
              className={`cursor-pointer rounded-lg px-2.5 py-1 font-medium transition ${
                scale === option
                  ? "bg-raised text-ink"
                  : "text-faint hover:text-muted"
              }`}
            >
              {option === "linear" ? "Linear" : "Log scale"}
            </button>
          ))}
        </div>
      </div>

      <div className="rounded-xl border border-line/80 bg-canvas/45 p-2 sm:p-3">
        {visibleEntries.length === 0 ? (
          <div className="grid h-64 place-items-center text-center text-sm text-muted">
            All series with CCU history are hidden. Select a series above or
            click Show all.
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
            className="h-auto w-full select-none"
            role="img"
            aria-label="Monthly average CCU comparison chart"
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoveredMonthIndex(null)}
          >
            {yTicks.map((tick) => {
              const y = yForValue(tick.raw);
              return (
                <g key={tick.fraction}>
                  <line
                    x1={PAD.left}
                    x2={CHART_WIDTH - PAD.right}
                    y1={y}
                    y2={y}
                    stroke="#2a3b50"
                    strokeOpacity={tick.fraction === 0 ? "0.95" : "0.55"}
                    strokeDasharray={tick.fraction === 0 ? undefined : "3 4"}
                  />
                  <text
                    x={PAD.left - 10}
                    y={y + 4}
                    textAnchor="end"
                    fill="#73869b"
                    fontSize="11"
                  >
                    {formatAxisTick(tick.raw)}
                  </text>
                </g>
              );
            })}

            <line
              x1={PAD.left}
              x2={PAD.left}
              y1={PAD.top}
              y2={PAD.top + PLOT_HEIGHT}
              stroke="#2a3b50"
            />

            {xTickIndexes.map((idx) => {
              const x = xForIndex(idx);
              const month = comparison.months[idx] ?? "";
              return (
                <g key={month}>
                  <line
                    x1={x}
                    x2={x}
                    y1={PAD.top + PLOT_HEIGHT}
                    y2={PAD.top + PLOT_HEIGHT + 5}
                    stroke="#2a3b50"
                  />
                  <text
                    x={x}
                    y={PAD.top + PLOT_HEIGHT + 21}
                    textAnchor="middle"
                    fill="#73869b"
                    fontSize="11"
                  >
                    {shortMonthLabel(month)}
                  </text>
                </g>
              );
            })}

            {activeMonthIndex !== null ? (
              <line
                x1={xForIndex(activeMonthIndex)}
                x2={xForIndex(activeMonthIndex)}
                y1={PAD.top}
                y2={PAD.top + PLOT_HEIGHT}
                stroke="#9fd4ea"
                strokeOpacity="0.45"
                strokeDasharray="4 4"
              />
            ) : null}

            {visibleEntries.map(({ series, color }) => {
              const segments = buildSegments(series.values, xForIndex, yForValue);
              const isSelected = series.role === "selected";
              const isEmphasized = hoveredAppId === series.app_id;
              const isDimmed =
                hoveredAppId !== null && hoveredAppId !== series.app_id;

              return (
                <g
                  key={series.app_id}
                  opacity={isDimmed ? 0.25 : 1}
                  style={{ transition: "opacity 150ms ease" }}
                >
                  {segments.map((segment, segIdx) => (
                    <g key={segIdx}>
                      {segment.points.length > 1 ? (
                        <path
                          d={segment.path}
                          fill="none"
                          stroke={color}
                          strokeWidth={
                            isEmphasized ? 3.2 : isSelected ? 2.5 : 1.8
                          }
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      ) : null}
                      {segment.points.map((pt) => {
                        const showDot =
                          segment.points.length === 1 ||
                          monthCount <= 30 ||
                          activeMonthIndex === pt.index;
                        if (!showDot) {
                          return null;
                        }
                        return (
                          <circle
                            key={pt.index}
                            cx={pt.x}
                            cy={pt.y}
                            r={activeMonthIndex === pt.index ? 4.5 : 2.8}
                            fill={color}
                            stroke="#09111b"
                            strokeWidth="1.2"
                          />
                        );
                      })}
                    </g>
                  ))}
                </g>
              );
            })}
          </svg>
        )}
      </div>

      <div className="rounded-xl border border-line/80 bg-canvas/35 px-4 py-3 text-xs">
        {activeMonthIndex !== null ? (
          <div>
            <p className="font-semibold text-ink">
              {formatMonthLabel(comparison.months[activeMonthIndex] ?? "")}{" "}
              <span className="font-mono font-normal text-faint">
                ({comparison.months[activeMonthIndex]})
              </span>
            </p>
            <ul className="mt-2 grid gap-x-6 gap-y-1.5 sm:grid-cols-2 lg:grid-cols-3">
              {seriesWithColors.map(({ series, color }) => {
                const rawVal = series.values[activeMonthIndex] ?? null;
                return (
                  <li
                    key={series.app_id}
                    className="flex items-center justify-between gap-3"
                  >
                    <span className="flex min-w-0 items-center gap-2 text-muted">
                      <span
                        className="size-2 shrink-0 rounded-full"
                        style={{
                          backgroundColor: series.has_ccu_history
                            ? color
                            : "#73869b",
                        }}
                      />
                      <span className="truncate">{series.name}</span>
                    </span>
                    <span
                      className={`shrink-0 font-mono ${
                        rawVal === null ? "text-faint" : "text-ink"
                      }`}
                    >
                      {rawVal === null
                        ? "No data"
                        : FULL_NUMBER.format(rawVal)}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
        ) : (
          <p className="text-faint">
            Hover across the chart to inspect monthly average CCU values. Gaps
            indicate months without observed records (not zeros);{" "}
            <span className="font-mono text-muted">0</span> marks genuine zero
            average CCU.
          </p>
        )}
      </div>
    </div>
  );
}
