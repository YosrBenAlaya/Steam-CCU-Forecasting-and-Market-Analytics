import { useMemo, useState, type MouseEvent } from "react";
import type { LifecycleCcuComparison } from "../lib/api";

const CLIENT_COLOR = "#eef1f6";
const SERIES_COLORS = [
  "#66c0f4",
  "#57c98a",
  "#e59348",
  "#a78bfa",
  "#38bdf8",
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

function transformValue(value: number, scale: ScaleMode): number {
  return scale === "log" ? Math.log10(1 + value) : value;
}

function buildSegments(
  values: ReadonlyArray<number | null>,
  xForIndex: (index: number) => number,
  yForValue: (value: number) => number,
): { path: string; points: { x: number; y: number; index: number }[] }[] {
  const segments: {
    path: string;
    points: { x: number; y: number; index: number }[];
  }[] = [];
  let current: { x: number; y: number; index: number }[] = [];

  for (let index = 0; index < values.length; index += 1) {
    const value = values[index];
    if (value === null || value === undefined || !Number.isFinite(value)) {
      if (current.length > 0) {
        segments.push({
          path: current
            .map(
              (pt, idx) =>
                `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`,
            )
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
        .map(
          (pt, idx) =>
            `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`,
        )
        .join(" "),
      points: current,
    });
  }

  return segments;
}

function pickTickIndexes(length: number, maxTicks = 8): number[] {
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

export function LifecycleCcuChart({
  comparison,
}: {
  comparison: LifecycleCcuComparison;
}) {
  const [hiddenAppIds, setHiddenAppIds] = useState<Set<number>>(
    () => new Set(),
  );
  const [hoveredAppId, setHoveredAppId] = useState<number | null>(null);
  const [hoveredOffsetIndex, setHoveredOffsetIndex] = useState<number | null>(
    null,
  );
  const [scale, setScale] = useState<ScaleMode>("linear");

  const seriesWithColors = useMemo(() => {
    let peerIndex = 0;
    return comparison.series.map((series) => {
      if (series.role === "client") {
        return { series, color: CLIENT_COLOR };
      }
      const color = seriesColor(peerIndex);
      peerIndex += 1;
      return { series, color };
    });
  }, [comparison.series]);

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

  if (comparison.month_offsets.length === 0 || !anySeriesHasData) {
    return (
      <div className="mt-4 rounded-lg border border-dashed border-line bg-canvas/45 px-5 py-10 text-center">
        <p className="text-sm font-medium text-ink">
          No post-launch CCU observations in this window
        </p>
        <p className="mt-1.5 text-sm text-muted">
          None of the recommended games have recorded monthly average CCU
          within the selected months-since-launch period. Try choosing a longer
          period.
        </p>
      </div>
    );
  }

  const offsetCount = comparison.month_offsets.length;
  const xForIndex = (index: number): number => {
    if (offsetCount <= 1) {
      return PAD.left + PLOT_WIDTH / 2;
    }
    return PAD.left + (index / (offsetCount - 1)) * PLOT_WIDTH;
  };

  const maxTransformed = transformValue(maxRawValue, scale);
  const yForValue = (value: number): number => {
    const ratio =
      maxTransformed > 0 ? transformValue(value, scale) / maxTransformed : 0;
    return PAD.top + PLOT_HEIGHT - ratio * PLOT_HEIGHT;
  };

  const xTickIndexes = pickTickIndexes(offsetCount);
  const activeOffsetIndex =
    hoveredOffsetIndex !== null &&
    hoveredOffsetIndex >= 0 &&
    hoveredOffsetIndex < offsetCount
      ? hoveredOffsetIndex
      : null;

  function handleMouseMove(event: MouseEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    const svgX = ((event.clientX - rect.left) / rect.width) * CHART_WIDTH;
    if (svgX < PAD.left || svgX > CHART_WIDTH - PAD.right) {
      setHoveredOffsetIndex(null);
      return;
    }
    if (offsetCount <= 1) {
      setHoveredOffsetIndex(0);
      return;
    }
    const ratio = (svgX - PAD.left) / PLOT_WIDTH;
    const nearest = Math.max(
      0,
      Math.min(offsetCount - 1, Math.round(ratio * (offsetCount - 1))),
    );
    setHoveredOffsetIndex(nearest);
  }

  return (
    <div className="mt-4 space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          {seriesWithColors.map(({ series, color }) => {
            const isHidden = hiddenAppIds.has(series.app_id);
            const noData = !series.has_ccu_history;
            const isClient = series.role === "client";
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
                className={`inline-flex items-center gap-2 rounded-md border px-2.5 py-1 text-xs transition ${
                  noData
                    ? "cursor-not-allowed border-line/70 bg-canvas/35 text-faint opacity-70"
                    : isHidden
                      ? "cursor-pointer border-line bg-canvas/35 text-faint hover:text-muted"
                      : isClient
                        ? "cursor-pointer border-ink/35 bg-raised text-ink hover:border-ink/60"
                        : "cursor-pointer border-line bg-raised/75 text-ink hover:border-steam-blue/50"
                }`}
              >
                <span
                  className={isClient ? "h-0.5 w-3 shrink-0 rounded-full" : "size-2.5 shrink-0 rounded-full"}
                  style={{
                    backgroundColor: noData || isHidden ? "transparent" : color,
                    border: `1.5px solid ${noData ? "#7c8799" : color}`,
                  }}
                />
                <span className="max-w-[14rem] truncate font-medium">
                  {series.name}
                </span>
                <span
                  className={`font-mono text-[0.65rem] tabular-nums ${
                    isClient ? "text-steam-blue" : "text-faint"
                  }`}
                >
                  {noData
                    ? "No CCU"
                    : isClient
                      ? "Your game"
                      : `${series.observed_months}m`}
                </span>
              </button>
            );
          })}
          {hiddenAppIds.size > 0 ? (
            <button
              type="button"
              onClick={() => setHiddenAppIds(new Set())}
              className="cursor-pointer rounded-md border border-line px-2.5 py-1 font-mono text-[0.7rem] text-steam-blue hover:border-steam-blue/50"
            >
              Show all
            </button>
          ) : null}
        </div>

        <div
          className="inline-flex rounded-lg border border-line bg-canvas/70 p-0.5 text-xs"
          role="group"
          aria-label="Chart Y-axis scale"
        >
          {(["linear", "log"] as const).map((option) => (
            <button
              key={option}
              type="button"
              onClick={() => setScale(option)}
              aria-pressed={scale === option}
              className={`cursor-pointer rounded-md px-2.5 py-1 font-medium transition ${
                scale === option
                  ? "bg-raised text-ink shadow-sm"
                  : "text-faint hover:text-muted"
              }`}
            >
              {option === "linear" ? "Linear" : "Log scale"}
            </button>
          ))}
        </div>
      </div>

      <div className="rounded-lg border border-line bg-canvas/55 p-2.5 sm:p-3">
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-1 font-mono text-[0.68rem] text-faint">
          <span>Monthly average CCU · {scale === "log" ? "log10(1 + CCU) scale" : "linear scale"}</span>
          <span>Bold white line = your game · gaps = missing months</span>
        </div>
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
            aria-label="Monthly average CCU aligned by months since launch"
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoveredOffsetIndex(null)}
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
                    stroke="#2d333f"
                    strokeOpacity={tick.fraction === 0 ? "1" : "0.65"}
                    strokeDasharray={tick.fraction === 0 ? undefined : "3 4"}
                  />
                  <text
                    x={PAD.left - 10}
                    y={y + 4}
                    textAnchor="end"
                    fill="#7c8799"
                    fontSize="10.5"
                    fontFamily="JetBrains Mono, ui-monospace, monospace"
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
              stroke="#2d333f"
            />

            {xTickIndexes.map((idx) => {
              const x = xForIndex(idx);
              const offset = comparison.month_offsets[idx] ?? 0;
              return (
                <g key={offset}>
                  <line
                    x1={x}
                    x2={x}
                    y1={PAD.top + PLOT_HEIGHT}
                    y2={PAD.top + PLOT_HEIGHT + 5}
                    stroke="#2d333f"
                  />
                  <text
                    x={x}
                    y={PAD.top + PLOT_HEIGHT + 21}
                    textAnchor="middle"
                    fill="#7c8799"
                    fontSize="10.5"
                    fontFamily="JetBrains Mono, ui-monospace, monospace"
                  >
                    {`M+${offset}`}
                  </text>
                </g>
              );
            })}

            {activeOffsetIndex !== null ? (
              <line
                x1={xForIndex(activeOffsetIndex)}
                x2={xForIndex(activeOffsetIndex)}
                y1={PAD.top}
                y2={PAD.top + PLOT_HEIGHT}
                stroke="#66c0f4"
                strokeOpacity="0.5"
                strokeDasharray="4 4"
              />
            ) : null}

            {visibleEntries.map(({ series, color }) => {
              const segments = buildSegments(series.values, xForIndex, yForValue);
              const isEmphasized = hoveredAppId === series.app_id;
              const isDimmed =
                hoveredAppId !== null && hoveredAppId !== series.app_id;

              return (
                <g
                  key={series.app_id}
                  opacity={isDimmed ? 0.22 : 1}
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
                            isEmphasized
                              ? 3.8
                              : series.role === "client"
                                ? 3
                                : 1.9
                          }
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      ) : null}
                      {segment.points.map((pt) => {
                        const showDot =
                          segment.points.length === 1 ||
                          offsetCount <= 30 ||
                          activeOffsetIndex === pt.index;
                        if (!showDot) {
                          return null;
                        }
                        return (
                          <circle
                            key={pt.index}
                            cx={pt.x}
                            cy={pt.y}
                            r={activeOffsetIndex === pt.index ? 4.5 : 2.8}
                            fill={color}
                            stroke="#0e1015"
                            strokeWidth="1.4"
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

      <div className="rounded-lg border border-line bg-canvas/45 px-4 py-3 text-xs">
        {activeOffsetIndex !== null ? (
          <div>
            <p className="font-mono font-semibold text-ink">
              {comparison.month_offsets[activeOffsetIndex] === 0
                ? "Launch month (M+0)"
                : `${comparison.month_offsets[activeOffsetIndex]} month${
                    comparison.month_offsets[activeOffsetIndex] === 1 ? "" : "s"
                  } after launch (M+${comparison.month_offsets[activeOffsetIndex]})`}
            </p>
            <ul className="mt-2 grid gap-x-6 gap-y-1.5 sm:grid-cols-2 lg:grid-cols-3">
              {seriesWithColors.map(({ series, color }) => {
                const rawVal = series.values[activeOffsetIndex] ?? null;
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
                            : "#7c8799",
                        }}
                      />
                      <span
                        className={`truncate ${
                          series.role === "client" ? "font-semibold text-ink" : ""
                        }`}
                      >
                        {series.name}
                      </span>
                    </span>
                    <span
                      className={`shrink-0 font-mono tabular-nums ${
                        rawVal === null
                          ? "text-faint"
                          : rawVal === 0
                            ? "text-steam-orange"
                            : "text-ink"
                      }`}
                    >
                      {rawVal === null
                        ? "No data"
                        : rawVal === 0
                          ? "0 (genuine)"
                          : FULL_NUMBER.format(rawVal)}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
        ) : (
          <div className="space-y-1 text-faint">
            <p>{comparison.coverage_note}</p>
            <p>
              Hover across the chart to compare your game&rsquo;s monthly
              average CCU against the five recommended games at the same stage
              after launch (<span className="font-mono text-muted">M+0</span> is
              the launch month). Genuine zero values are plotted at 0; missing
              months remain broken gaps.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
