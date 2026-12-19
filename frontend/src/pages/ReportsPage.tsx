import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Button, PageHeader, Panel, PanelTitle } from "../components/ui";
import {
  isStoredProfileRecommendation,
  useOptionalWorkspaceResults,
} from "../context/workspace-results-context";
import { formatMonthLabel } from "../lib/observations";
import {
  formatComparisonPeriodLabel,
  formatPriceUsd,
} from "../lib/recommendations";
import {
  buildCombinedReport,
  downloadGeneratedReport,
  type GeneratedReport,
  type ReportFormat,
} from "../lib/reports";

const CCU_NUMBER = new Intl.NumberFormat("en", {
  maximumFractionDigits: 2,
});

const FORMAT_OPTIONS: ReadonlyArray<{ value: ReportFormat; label: string }> = [
  { value: "md", label: "Markdown (.md)" },
  { value: "csv", label: "CSV (.csv)" },
  { value: "json", label: "JSON (.json)" },
];

function formatTimestamp(isoTimestamp: string): string {
  const parsed = Date.parse(isoTimestamp);
  if (!Number.isFinite(parsed)) {
    return isoTimestamp;
  }
  return new Intl.DateTimeFormat("en", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(parsed));
}

const REPORT_PREVIEW_STORAGE_KEY = "steam-launch-advisor:report-preview:v1";

type StoredPreviewState = {
  previewActive: boolean;
  reportFormat: ReportFormat;
  exportedAt: string;
};

function isValidFormat(value: unknown): value is ReportFormat {
  return value === "md" || value === "csv" || value === "json";
}

function readStoredPreviewState(): StoredPreviewState {
  if (typeof globalThis.sessionStorage === "undefined") {
    return { previewActive: false, reportFormat: "md", exportedAt: "" };
  }
  try {
    const raw = globalThis.sessionStorage.getItem(REPORT_PREVIEW_STORAGE_KEY);
    if (!raw) {
      return { previewActive: false, reportFormat: "md", exportedAt: "" };
    }
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== "object" || parsed === null) {
      return { previewActive: false, reportFormat: "md", exportedAt: "" };
    }
    const rec = parsed as Record<string, unknown>;
    const reportFormat = isValidFormat(rec.reportFormat)
      ? rec.reportFormat
      : "md";
    const exportedAt =
      typeof rec.exportedAt === "string" && Number.isFinite(Date.parse(rec.exportedAt))
        ? rec.exportedAt
        : "";
    const previewActive = rec.previewActive === true && Boolean(exportedAt);
    return { previewActive, reportFormat, exportedAt };
  } catch {
    return { previewActive: false, reportFormat: "md", exportedAt: "" };
  }
}

function writeStoredPreviewState(state: StoredPreviewState): void {
  if (typeof globalThis.sessionStorage === "undefined") {
    return;
  }
  try {
    globalThis.sessionStorage.setItem(
      REPORT_PREVIEW_STORAGE_KEY,
      JSON.stringify(state),
    );
  } catch {
    // Ignore storage quota or private-mode errors safely.
  }
}

function formatByteSize(text: string): string {
  const bytes = new TextEncoder().encode(text).length;
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function StatusPill({
  tone,
  children,
}: {
  tone: "ready" | "available" | "missing" | "partial" | "error";
  children: string;
}) {
  const styles = {
    ready: "border-steam-green/35 bg-steam-green/10 text-steam-green",
    available: "border-steam-blue/35 bg-steam-blue/10 text-steam-blue",
    partial: "border-steam-orange/35 bg-steam-orange/10 text-steam-orange",
    missing: "border-line bg-raised/70 text-muted",
    error: "border-steam-orange/45 bg-steam-orange/15 text-steam-orange",
  }[tone];

  const dot = {
    ready: "bg-steam-green",
    available: "bg-steam-blue",
    partial: "bg-steam-orange",
    missing: "bg-faint",
    error: "bg-steam-orange",
  }[tone];

  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[0.65rem] font-semibold tracking-[0.08em] uppercase ${styles}`}
    >
      <span className={`size-1.5 rounded-full ${dot}`} />
      {children}
    </span>
  );
}

function FormatSelector({
  value,
  disabled = false,
  label,
  onChange,
}: {
  value: ReportFormat;
  disabled?: boolean;
  label: string;
  onChange: (format: ReportFormat) => void;
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-line bg-canvas/70 p-1"
    >
      {FORMAT_OPTIONS.map((option) => {
        const selected = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={selected}
            disabled={disabled}
            onClick={() => onChange(option.value)}
            className={`cursor-pointer rounded-md border px-3 py-1.5 font-mono text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 ${
              selected
                ? "border-steam-blue/50 bg-accent-strong text-white"
                : "border-transparent text-muted hover:bg-raised hover:text-ink"
            }`}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}

function ReportPreviewPanel({
  report,
  emptyHint,
}: {
  report: GeneratedReport | null;
  emptyHint: string;
}) {
  if (!report) {
    return (
      <div className="mt-5 rounded-lg border border-dashed border-line bg-canvas/45 px-4 py-8 text-center text-xs leading-relaxed text-muted">
        {emptyHint}
      </div>
    );
  }

  const lineCount = report.content.split(/\r?\n/).length;

  return (
    <div className="mt-5 overflow-hidden rounded-lg border border-line bg-canvas/75">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-rail px-4 py-2.5 text-xs">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="rounded border border-steam-blue/35 bg-steam-blue/10 px-1.5 py-0.5 font-mono text-[0.62rem] font-semibold text-steam-blue uppercase">
            {report.format}
          </span>
          <span className="truncate font-mono text-ink">{report.filename}</span>
        </div>
        <div className="flex flex-wrap items-center gap-3 font-mono text-[0.68rem] text-faint tabular-nums">
          <span>{lineCount} lines</span>
          <span>{formatByteSize(report.content)}</span>
          <span>Generated {formatTimestamp(report.generatedAt)}</span>
        </div>
      </div>
      <pre className="max-h-96 overflow-auto p-4 font-mono text-xs leading-relaxed whitespace-pre text-muted">
        {report.content}
      </pre>
    </div>
  );
}

function tryBuildReport(
  builder: () => GeneratedReport,
): { report: GeneratedReport | null; error: string | null } {
  try {
    return { report: builder(), error: null };
  } catch (error) {
    return {
      report: null,
      error:
        error instanceof Error
          ? error.message
          : "Unable to generate this report.",
    };
  }
}

export function ReportsPage() {
  const workspaceResults = useOptionalWorkspaceResults();
  const latestForecast = workspaceResults?.latestForecast ?? null;
  const latestRecommendation = workspaceResults?.latestRecommendation ?? null;
  const hasAnyResult = Boolean(latestForecast || latestRecommendation);
  const hasBothResults = Boolean(latestForecast && latestRecommendation);

  const [initialPreview] = useState<StoredPreviewState>(readStoredPreviewState);
  const [reportFormat, setReportFormat] = useState<ReportFormat>(
    initialPreview.reportFormat,
  );
  const [previewActive, setPreviewActive] = useState(
    initialPreview.previewActive,
  );
  const [exportedAt, setExportedAt] = useState<string>(
    initialPreview.exportedAt,
  );
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const generation = useMemo(() => {
    if (!previewActive || !hasAnyResult) {
      return { report: null, error: null };
    }
    const timestamp =
      exportedAt ||
      latestRecommendation?.generatedAt ||
      latestForecast?.generatedAt ||
      "";
    return tryBuildReport(() =>
      buildCombinedReport(
        latestForecast,
        latestRecommendation,
        reportFormat,
        timestamp,
      ),
    );
  }, [
    exportedAt,
    hasAnyResult,
    latestForecast,
    latestRecommendation,
    previewActive,
    reportFormat,
  ]);

  const combinedError = downloadError ?? generation.error;

  const missingSectionLabel = !latestForecast && !latestRecommendation
    ? "Neither forecast nor game comparison results are saved yet."
    : !latestForecast
      ? "The Next-Month CCU Forecast section is not yet available. Run a prediction on the Predict page to complete this report."
      : !latestRecommendation
        ? "The Game Comparison Analysis section is not yet available. Run a comparison on the Game Comparison page to complete this report."
        : null;

  function onGenerate() {
    setDownloadError(null);
    if (!hasAnyResult) {
      return;
    }
    const nextTimestamp = new Date().toISOString();
    setExportedAt(nextTimestamp);
    setPreviewActive(true);
    writeStoredPreviewState({
      previewActive: true,
      reportFormat,
      exportedAt: nextTimestamp,
    });
  }

  function onChangeFormat(nextFormat: ReportFormat) {
    setDownloadError(null);
    setReportFormat(nextFormat);
    if (previewActive && hasAnyResult) {
      const nextTimestamp = new Date().toISOString();
      setExportedAt(nextTimestamp);
      writeStoredPreviewState({
        previewActive: true,
        reportFormat: nextFormat,
        exportedAt: nextTimestamp,
      });
    } else {
      writeStoredPreviewState({
        previewActive: false,
        reportFormat: nextFormat,
        exportedAt,
      });
    }
  }

  function onDownload() {
    if (!generation.report) {
      return;
    }
    try {
      setDownloadError(null);
      downloadGeneratedReport(generation.report);
    } catch (error) {
      setDownloadError(
        error instanceof Error
          ? error.message
          : "Unable to download the combined report.",
      );
    }
  }

  const profileRec = isStoredProfileRecommendation(latestRecommendation)
    ? latestRecommendation
    : null;
  const legacyRec =
    latestRecommendation && !isStoredProfileRecommendation(latestRecommendation)
      ? latestRecommendation
      : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-line pb-5">
        <div className="min-w-0 flex-1 [&>header]:mb-0">
          <PageHeader
            kicker="Workspace reports"
            title="Reports"
            lede="Review your saved forecast and similar-game comparison results, then export one combined analysis report in Markdown, CSV, or JSON."
          />
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2 rounded-lg border border-line bg-panel px-3 py-2 font-mono text-[0.66rem]">
          <span className="inline-flex items-center gap-1.5 text-muted">
            <span
              className={`size-1.5 rounded-full ${
                latestForecast ? "bg-steam-green" : "bg-faint/50"
              }`}
            />
            Forecast
          </span>
          <span className="text-line">·</span>
          <span className="inline-flex items-center gap-1.5 text-muted">
            <span
              className={`size-1.5 rounded-full ${
                latestRecommendation ? "bg-steam-orange" : "bg-faint/50"
              }`}
            />
            Comparison
          </span>
          <span className="text-line">·</span>
          <span className="text-steam-blue">MD · CSV · JSON</span>
        </div>
      </div>

      {/* Saved Report Sections */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel className="border-t-2 border-t-steam-green p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[0.64rem] font-semibold tracking-[0.12em] text-steam-green uppercase">
                Forecast report section
              </p>
              <h2 className="mt-0.5 font-display text-lg font-bold tracking-tight text-ink">
                1. Next-month Forecast
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-muted">
                Submitted monthly CCU history and predicted next-month average
                CCU.
              </p>
            </div>
            <StatusPill tone={latestForecast ? "ready" : "missing"}>
              {latestForecast ? "Result saved" : "No forecast yet"}
            </StatusPill>
          </div>

          {latestForecast ? (
            <dl className="mt-4 grid gap-3 rounded-lg border border-line bg-canvas/55 p-4 text-xs sm:grid-cols-2">
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Game name
                </dt>
                <dd className="mt-1 font-display text-sm font-bold text-ink">
                  {latestForecast.response.game_name}
                </dd>
              </div>
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Predicted average CCU
                </dt>
                <dd className="mt-1 font-mono text-sm font-bold text-steam-green tabular-nums">
                  {CCU_NUMBER.format(
                    latestForecast.response.predicted_avg_ccu,
                  )}
                </dd>
              </div>
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Input month
                </dt>
                <dd className="mt-1 font-mono text-ink tabular-nums">
                  {formatMonthLabel(latestForecast.response.input_month)} (
                  {latestForecast.response.input_month})
                </dd>
              </div>
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Prediction month
                </dt>
                <dd className="mt-1 font-mono text-ink tabular-nums">
                  {formatMonthLabel(latestForecast.response.prediction_month)} (
                  {latestForecast.response.prediction_month})
                </dd>
              </div>
              <div className="border-t border-line/70 pt-2.5 sm:col-span-2">
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Generated
                </dt>
                <dd className="mt-1 font-mono text-muted tabular-nums">
                  {formatTimestamp(latestForecast.generatedAt)}
                </dd>
              </div>
            </dl>
          ) : (
            <div className="mt-4 flex flex-col items-start justify-between gap-3 rounded-lg border border-dashed border-line bg-canvas/45 p-4">
              <div>
                <p className="text-sm font-medium text-ink">
                  No forecast result is saved in this session yet.
                </p>
                <p className="mt-1 text-xs leading-relaxed text-muted">
                  Run a next-month CCU prediction to include this section in the
                  combined report.
                </p>
              </div>
              <Link
                to="/predict"
                className="inline-flex h-9 shrink-0 items-center justify-center rounded-md bg-accent-strong px-3.5 text-xs font-semibold text-white transition hover:bg-[#2388c9]"
              >
                Go to Predict
              </Link>
            </div>
          )}
        </Panel>

        <Panel className="border-t-2 border-t-steam-orange p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[0.64rem] font-semibold tracking-[0.12em] text-steam-orange uppercase">
                Comparison report section
              </p>
              <h2 className="mt-0.5 font-display text-lg font-bold tracking-tight text-ink">
                2. Game Comparison Analysis
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-muted">
                Client profile, top 5 similar games, price/launch comparisons,
                characteristics, and lifecycle CCU alignment.
              </p>
            </div>
            <StatusPill tone={latestRecommendation ? "available" : "missing"}>
              {latestRecommendation ? "Result saved" : "No comparison yet"}
            </StatusPill>
          </div>

          {profileRec ? (
            <dl className="mt-4 grid gap-3 rounded-lg border border-line bg-canvas/55 p-4 text-xs sm:grid-cols-2">
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Game name
                </dt>
                <dd className="mt-1 font-display text-sm font-bold text-ink">
                  {profileRec.response.input_profile.game_name ??
                    "Untitled game"}
                </dd>
              </div>
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Launch date &amp; price
                </dt>
                <dd className="mt-1 font-mono text-ink tabular-nums">
                  {profileRec.response.input_profile.launch_date} ·{" "}
                  {formatPriceUsd(profileRec.response.input_profile.price)}
                </dd>
              </div>
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Similar games
                </dt>
                <dd className="mt-1 font-semibold text-steam-orange tabular-nums">
                  {profileRec.response.recommendations.length} recommendation
                  {profileRec.response.recommendations.length === 1 ? "" : "s"}
                </dd>
              </div>
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Lifecycle window
                </dt>
                <dd className="mt-1 text-ink tabular-nums">
                  {formatComparisonPeriodLabel(
                    profileRec.response.comparison_period,
                  )}{" "}
                  (
                  {
                    profileRec.response.lifecycle_ccu_comparison.month_offsets
                      .length
                  }
                  m aligned)
                </dd>
              </div>
              <div className="border-t border-line/70 pt-2.5 sm:col-span-2">
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Generated
                </dt>
                <dd className="mt-1 font-mono text-muted tabular-nums">
                  {formatTimestamp(profileRec.generatedAt)}
                </dd>
              </div>
            </dl>
          ) : legacyRec ? (
            <dl className="mt-4 grid gap-3 rounded-lg border border-line bg-canvas/55 p-4 text-xs sm:grid-cols-2">
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Selected game
                </dt>
                <dd className="mt-1 font-display text-sm font-bold text-ink">
                  {legacyRec.response.selected_game.name} (AppID{" "}
                  {legacyRec.response.selected_game.app_id})
                </dd>
              </div>
              <div>
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Similar games
                </dt>
                <dd className="mt-1 text-ink tabular-nums">
                  {legacyRec.response.recommendations.length} recommendation
                  {legacyRec.response.recommendations.length === 1 ? "" : "s"}
                </dd>
              </div>
              <div className="border-t border-line/70 pt-2.5 sm:col-span-2">
                <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Generated
                </dt>
                <dd className="mt-1 font-mono text-muted tabular-nums">
                  {formatTimestamp(legacyRec.generatedAt)}
                </dd>
              </div>
            </dl>
          ) : (
            <div className="mt-4 flex flex-col items-start justify-between gap-3 rounded-lg border border-dashed border-line bg-canvas/45 p-4">
              <div>
                <p className="text-sm font-medium text-ink">
                  No game comparison result is saved in this session yet.
                </p>
                <p className="mt-1 text-xs leading-relaxed text-muted">
                  Run a comparison on the Game Comparison page to include this
                  section in the combined report.
                </p>
              </div>
              <Link
                to="/recommendations"
                className="inline-flex h-9 shrink-0 items-center justify-center rounded-md bg-accent-strong px-3.5 text-xs font-semibold text-white transition hover:bg-[#2388c9]"
              >
                Go to Game Comparison
              </Link>
            </div>
          )}
        </Panel>
      </div>

      {/* Combined Analysis Report Builder & Download */}
      <Panel className="border-t-2 border-t-steam-blue p-5">
        <PanelTitle
          title="Combined Analysis Report"
          detail="Generates one ordered report containing both your next-month forecast and your game comparison analysis. Unavailable sections are explicitly noted rather than invented."
          action={
            <StatusPill
              tone={
                combinedError
                  ? "error"
                  : generation.report
                    ? "ready"
                    : hasBothResults
                      ? "available"
                      : hasAnyResult
                        ? "partial"
                        : "missing"
              }
            >
              {combinedError
                ? "Error"
                : generation.report
                  ? "Preview ready"
                  : hasBothResults
                    ? "Both sections ready"
                    : hasAnyResult
                      ? "Partial report ready"
                      : "Waiting for results"}
            </StatusPill>
          }
        />

        {missingSectionLabel ? (
          <div
            className="mt-4 rounded-r-md border border-steam-orange/35 border-l-2 border-l-steam-orange bg-steam-orange/10 px-4 py-3 text-xs text-ink"
            role="status"
          >
            <p className="font-semibold text-steam-orange">
              Section availability
            </p>
            <p className="mt-1 text-muted">{missingSectionLabel}</p>
          </div>
        ) : null}

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-canvas/45 p-3.5">
          <FormatSelector
            value={reportFormat}
            disabled={!hasAnyResult}
            label="Combined analysis report format"
            onChange={onChangeFormat}
          />
          <div className="flex flex-wrap items-center gap-2">
            <Button disabled={!hasAnyResult} onClick={onGenerate}>
              Generate
            </Button>
            <Button
              variant="secondary"
              disabled={!generation.report}
              onClick={onDownload}
            >
              Download
            </Button>
          </div>
        </div>

        {generation.report ? (
          <p className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[0.72rem] text-faint">
            <span>
              Ready to download:{" "}
              <span className="font-mono text-muted">
                {generation.report.filename}
              </span>
            </span>
            <span className="font-mono">
              Persisted in browser session
            </span>
          </p>
        ) : null}

        {combinedError ? (
          <div
            className="mt-4 rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3 text-xs"
            role="alert"
          >
            <p className="font-semibold text-steam-orange">
              Report generation error
            </p>
            <p className="mt-1 text-ink">{combinedError}</p>
          </div>
        ) : null}

        <ReportPreviewPanel
          report={generation.report}
          emptyHint={
            hasAnyResult
              ? "Select Markdown, CSV, or JSON and click Generate to preview the combined analysis report before downloading."
              : "Run a next-month forecast and/or a similar game comparison first to generate the combined report."
          }
        />
      </Panel>
    </div>
  );
}
